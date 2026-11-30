import io
import os
import re
import json
import base64
import unicodedata
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import StreamingResponse
from openpyxl.styles import Font, Alignment
from openpyxl.utils import get_column_letter

app = FastAPI(
    title="Ollama Gemma 4 Vision API",
    description=(
        "Backend en FastAPI que analiza la imagen de una factura con Gemma 4 en Ollama "
        "y devuelve un archivo Excel con los datos extraídos. "
        "Incluye /analyze (Ollama local) y /analyze-remote (Ollama en la red de Tailscale)."
    ),
    version="2.1.0",
)  

OLLAMA_URL = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "gemma4"
REMOTE_OLLAMA_URL = os.getenv(
    "OLLAMA_REMOTE_URL", "http://100.67.178.37:11434/api/generate"
)
REMOTE_DEFAULT_MODEL = "gemma4:latest"
DEFAULT_OLLAMA_TIMEOUT = 240.0
XLSX_MEDIA_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

EXTRACTION_PROMPT = """Eres un sistema experto en extracción de datos de facturas manuscritas e impresas.

Analiza la imagen y devuelve EXCLUSIVAMENTE un objeto JSON válido.
Reglas obligatorias:
1. No escribas explicaciones, saludos, markdown ni bloques de código.
2. Usa comillas dobles, sin comas finales, y escapa las comillas internas.
3. Devuelve números como números: sin símbolos de moneda, sin separadores de miles y con punto decimal.
4. No incluyas las filas de subtotal, IVA ni total dentro de "items"; van solo en "resumen".
5. Incluye TODAS las líneas de artículos/servicios, aunque falten datos.
6. Si un dato no aparece o es ilegible, usa null. No inventes valores.
7. En "concepto" copia el texto tal cual; corrige solo errores evidentes de OCR.
8. "fecha_texto": copia la fecha exactamente como aparece en la factura.
   "fecha": conviértela a YYYY-MM-DD usando el mismo día y mes de "fecha_texto"; si no es posible, null.
9. "moneda": código ISO de 3 letras (COP, USD, EUR...) si es deducible; si no, null.
10. "advertencias": solo para datos ilegibles, ambiguos o faltantes. No copies notas legales ni textos de la factura.
11. Si "total_linea" no aparece, calcúlalo como cantidad * precio_unitario solo si ambos existen; si no, null.
12. Busca el cliente en el encabezado o junto a etiquetas como "Cliente", "Señor(es)", "Facturar a".

Estructura exacta:
{
  "id_factura": "string | null",
  "fecha": "YYYY-MM-DD | null",
  "fecha_texto": "string | null",
  "cliente": "string | null",
  "moneda": "string | null",
  "items": [
    {
      "concepto": "string",
      "cantidad": number | null,
      "precio_unitario": number | null,
      "total_linea": number | null
    }
  ],
  "resumen": {
    "subtotal": number | null,
    "iva": number | null,
    "total": number | null
  },
  "advertencias": ["string"]
}"""

# Esquema que se pasa a Ollama en "format" para forzar la estructura de la respuesta.
INVOICE_SCHEMA = {
    "type": "object",
    "properties": {
        "id_factura": {"type": ["string", "null"]},
        "fecha": {"type": ["string", "null"]},
        "fecha_texto": {"type": ["string", "null"]},
        "cliente": {"type": ["string", "null"]},
        "moneda": {"type": ["string", "null"]},
        "items": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "concepto": {"type": "string"},
                    "cantidad": {"type": ["number", "null"]},
                    "precio_unitario": {"type": ["number", "null"]},
                    "total_linea": {"type": ["number", "null"]},
                },
                "required": ["concepto", "cantidad", "precio_unitario", "total_linea"],
            },
        },
        "resumen": {
            "type": "object",
            "properties": {
                "subtotal": {"type": ["number", "null"]},
                "iva": {"type": ["number", "null"]},
                "total": {"type": ["number", "null"]},
            },
            "required": ["subtotal", "iva", "total"],
        },
        "advertencias": {"type": "array", "items": {"type": "string"}},
    },
    "required": [
        "id_factura",
        "fecha",
        "fecha_texto",
        "cliente",
        "moneda",
        "items",
        "resumen",
        "advertencias",
    ],
}

MESES_ES = {
    "enero": 1,
    "febrero": 2,
    "marzo": 3,
    "abril": 4,
    "mayo": 5,
    "junio": 6,
    "julio": 7,
    "agosto": 8,
    "septiembre": 9,
    "setiembre": 9,
    "octubre": 10,
    "noviembre": 11,
    "diciembre": 12,
}


def _strip_accents(text: str) -> str:
    return "".join(
        char
        for char in unicodedata.normalize("NFD", text)
        if unicodedata.category(char) != "Mn"
    )


def normalizar_fecha(fecha_texto: Optional[str], fecha_iso: Optional[str]) -> Optional[str]:
    """Normaliza una fecha a YYYY-MM-DD, priorizando el texto original de la factura."""
    if fecha_texto:
        text = str(fecha_texto).strip()
        try:
            return date.fromisoformat(text).isoformat()
        except ValueError:
            pass

        plain = _strip_accents(text).lower()
        year_match = re.search(r"\b(19|20)\d{2}\b", plain)
        month = next(
            (num for name, num in MESES_ES.items() if re.search(rf"\b{name}\b", plain)),
            None,
        )
        if year_match and month:
            without_year = re.sub(r"\b(19|20)\d{2}\b", " ", plain)
            day_match = re.search(r"\b(\d{1,2})\b", without_year)
            if day_match:
                try:
                    return date(
                        int(year_match.group(0)), month, int(day_match.group(1))
                    ).isoformat()
                except ValueError:
                    pass

        numeric_match = re.search(
            r"\b(\d{1,2})[/\-.](\d{1,2})[/\-.](\d{2,4})\b", plain
        )
        if numeric_match:
            day, month_num, year = (
                int(numeric_match.group(1)),
                int(numeric_match.group(2)),
                int(numeric_match.group(3)),
            )
            if year < 100:
                year += 2000
            try:
                return date(year, month_num, day).isoformat()
            except ValueError:
                pass

    if fecha_iso:
        text = str(fecha_iso).strip()
        try:
            return date.fromisoformat(text).isoformat()
        except ValueError:
            match = re.search(r"(\d{4})-(\d{1,2})-(\d{1,2})", text)
            if match:
                try:
                    return date(
                        int(match.group(1)), int(match.group(2)), int(match.group(3))
                    ).isoformat()
                except ValueError:
                    pass
    return None


def query_ollama_vision(
    prompt: str,
    image_bytes: bytes,
    model: str = DEFAULT_MODEL,
    response_format=INVOICE_SCHEMA,
    ollama_timeout: Optional[float] = None,
    ollama_url: str = OLLAMA_URL,
) -> str:
    """Envía la imagen en base64 y el prompt a Ollama y retorna la respuesta generada."""
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")

    payload = {
        "model": model,
        "prompt": prompt,
        "images": [image_b64],
        "stream": False,
        "options": {"temperature": 0},
    }
    if response_format is not None:
        payload["format"] = response_format

    timeout = DEFAULT_OLLAMA_TIMEOUT if ollama_timeout is None else ollama_timeout

    try:
        response = requests.post(ollama_url, json=payload, timeout=timeout)
        response.raise_for_status()
        return response.json().get("response", "")
    except requests.exceptions.RequestException as e:
        raise HTTPException(
            status_code=502,
            detail=f"Error al comunicarse con Ollama: {str(e)}",
        )


def parse_json_response(raw: str):
    """Extrae el JSON de la respuesta del modelo tolerando texto y bloques markdown."""
    cleaned = raw.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for opener, closer in (("{", "}"), ("[", "]")):
        start = cleaned.find(opener)
        end = cleaned.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue

    raise ValueError("La respuesta del modelo no contiene JSON válido.")


def response_to_dataframes(data):
    """Convierte el JSON del modelo en el DataFrame de la factura y el del resumen."""
    if isinstance(data, list):
        data = {"items": data}
    if not isinstance(data, dict):
        raise ValueError("La respuesta JSON no es un objeto ni una lista.")

    items = data.get("items")
    if not isinstance(items, list):
        items = next(
            (
                value
                for value in data.values()
                if isinstance(value, list)
                and value
                and isinstance(value[0], dict)
            ),
            [],
        )
    items = [item for item in items if isinstance(item, dict)]

    df = pd.DataFrame(items).rename(
        columns={
            "concepto": "Concepto",
            "cantidad": "Cantidad",
            "precio_unitario": "Precio_Unitario",
            "total_linea": "Total_Linea",
        }
    )
    for column in ("Concepto", "Cantidad", "Precio_Unitario", "Total_Linea"):
        if column not in df.columns:
            df[column] = None
    df = df[["Concepto", "Cantidad", "Precio_Unitario", "Total_Linea"]]

    for column in ("Cantidad", "Precio_Unitario", "Total_Linea"):
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # Si el modelo no devolvió el total de la línea, se calcula cuando es posible.
    missing_total = (
        df["Total_Linea"].isna()
        & df["Cantidad"].notna()
        & df["Precio_Unitario"].notna()
    )
    df.loc[missing_total, "Total_Linea"] = (
        df.loc[missing_total, "Cantidad"] * df.loc[missing_total, "Precio_Unitario"]
    )

    fecha = normalizar_fecha(data.get("fecha_texto"), data.get("fecha"))
    df.insert(0, "ID_Factura", data.get("id_factura"))
    df.insert(1, "Fecha", fecha)
    df.insert(2, "Cliente", data.get("cliente"))

    resumen = data.get("resumen") if isinstance(data.get("resumen"), dict) else {}
    resumen_df = pd.DataFrame(
        [
            {"Concepto": "Subtotal", "Valor": resumen.get("subtotal")},
            {"Concepto": "IVA", "Valor": resumen.get("iva")},
            {"Concepto": "Total", "Valor": resumen.get("total")},
        ]
    )
    resumen_df["Valor"] = pd.to_numeric(resumen_df["Valor"], errors="coerce")

    advertencias = data.get("advertencias") or []
    if not isinstance(advertencias, list):
        advertencias = [advertencias]
    advertencias = [str(item) for item in advertencias if item]

    return df, resumen_df, advertencias


def _format_sheet(ws, df: pd.DataFrame, numeric_columns=()):
    """Aplica encabezado en negrita, panel congelado y ancho automático."""
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.alignment = Alignment(horizontal="center")

    ws.freeze_panes = "A2"

    for index, column in enumerate(df.columns, start=1):
        values = [str(value) for value in df[column].tolist()]
        max_length = max([len(str(column))] + [len(value) for value in values])
        ws.column_dimensions[get_column_letter(index)].width = min(
            max(max_length + 2, 10), 60
        )

    for column in numeric_columns:
        if column not in df.columns:
            continue
        column_index = df.columns.get_loc(column) + 1
        for row in range(2, len(df) + 2):
            ws.cell(row=row, column=column_index).number_format = "#,##0.00"


def build_excel_bytes(
    df: pd.DataFrame,
    resumen_df: pd.DataFrame,
    advertencias: list,
) -> io.BytesIO:
    """Genera el archivo .xlsx en memoria."""
    buffer = io.BytesIO()

    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Factura")
        _format_sheet(
            writer.sheets["Factura"],
            df,
            numeric_columns=("Cantidad", "Precio_Unitario", "Total_Linea"),
        )

        resumen_df.to_excel(writer, index=False, sheet_name="Resumen")
        _format_sheet(
            writer.sheets["Resumen"],
            resumen_df,
            numeric_columns=("Valor",),
        )

        if advertencias:
            advertencias_df = pd.DataFrame({"Advertencias": advertencias})
            advertencias_df.to_excel(writer, index=False, sheet_name="Advertencias")
            ws = writer.sheets["Advertencias"]
            for cell in ws[1]:
                cell.font = Font(bold=True)
            ws.freeze_panes = "A2"
            ws.column_dimensions["A"].width = 80

    buffer.seek(0)
    return buffer


async def _analyze_invoice(
    file: UploadFile,
    model: Optional[str],
    instruccion_extra: Optional[str],
    ollama_timeout: Optional[float],
    ollama_url: str,
    default_model: str,
) -> StreamingResponse:
    """Lógica compartida por /analyze y /analyze-remote."""
    if ollama_timeout is not None and ollama_timeout <= 0:
        raise HTTPException(
            status_code=422,
            detail="ollama_timeout debe ser un número mayor que 0.",
        )

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="El archivo enviado no es una imagen válida.",
        )

    image_bytes = await file.read()
    if not image_bytes:
        raise HTTPException(status_code=400, detail="El archivo de imagen está vacío.")

    prompt = EXTRACTION_PROMPT
    if instruccion_extra and instruccion_extra.strip():
        prompt += f"\n\nInstrucción adicional del usuario:\n{instruccion_extra.strip()}"

    raw_response = query_ollama_vision(
        prompt=prompt,
        image_bytes=image_bytes,
        model=model or default_model,
        ollama_timeout=ollama_timeout,
        ollama_url=ollama_url,
    )

    try:
        data = parse_json_response(raw_response)
        df, resumen_df, advertencias = response_to_dataframes(data)
    except (ValueError, TypeError) as e:
        raise HTTPException(
            status_code=422,
            detail={
                "message": f"No se pudo interpretar la respuesta del modelo: {str(e)}",
                "raw_response": raw_response,
            },
        )

    buffer = build_excel_bytes(df, resumen_df, advertencias)

    base_name = Path(file.filename or "factura").stem
    headers = {
        "Content-Disposition": f'attachment; filename="{base_name}.xlsx"'
    }

    return StreamingResponse(
        buffer,
        media_type=XLSX_MEDIA_TYPE,
        headers=headers,
    )


@app.post("/analyze")
async def analyze_invoice(
    file: UploadFile = File(..., description="Imagen de la factura (PNG, JPG, WEBP, etc.)"),
    model: Optional[str] = Form(DEFAULT_MODEL, description="Nombre del modelo Ollama"),
    instruccion_extra: Optional[str] = Form(
        None, description="Instrucción adicional opcional para el modelo"
    ),
    ollama_timeout: Optional[float] = Form(
        None,
        description="Límite de tiempo en segundos contra Ollama. Opcional; si se omite, se usa el valor por defecto.",
    ),
):
    """
    Recibe la imagen de una factura, extrae sus datos con Ollama local y devuelve un Excel (.xlsx).
    """
    return await _analyze_invoice(
        file=file,
        model=model,
        instruccion_extra=instruccion_extra,
        ollama_timeout=ollama_timeout,
        ollama_url=OLLAMA_URL,
        default_model=DEFAULT_MODEL,
    )


@app.post("/analyze-remote")
async def analyze_invoice_remote(
    file: UploadFile = File(..., description="Imagen de la factura (PNG, JPG, WEBP, etc.)"),
    model: Optional[str] = Form(
        REMOTE_DEFAULT_MODEL, description="Nombre del modelo Ollama en el servidor remoto"
    ),
    instruccion_extra: Optional[str] = Form(
        None, description="Instrucción adicional opcional para el modelo"
    ),
    ollama_timeout: Optional[float] = Form(
        None,
        description="Límite de tiempo en segundos contra Ollama. Opcional; si se omite, se usa el valor por defecto.",
    ),
):
    """
    Recibe la imagen de una factura, la analiza con Ollama en la red de Tailscale
    (100.67.178.37:11434) con Gemma 4 y devuelve un Excel (.xlsx).
    """
    return await _analyze_invoice(
        file=file,
        model=model,
        instruccion_extra=instruccion_extra,
        ollama_timeout=ollama_timeout,
        ollama_url=REMOTE_OLLAMA_URL,
        default_model=REMOTE_DEFAULT_MODEL,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
