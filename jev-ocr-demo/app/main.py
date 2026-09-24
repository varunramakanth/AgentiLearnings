"""FastAPI app: upload a document -> OCR (Tesseract) -> classify (Jev) -> JSON for the UI."""

import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from typesafe_sdk import TypeSafeError

from app.classifier import DEFAULT_CATEGORIES, classify_text, jev_enabled
from app.ocr import TesseractMissingError, UnsupportedDocumentError, ocr_document

STATIC_DIR = Path(__file__).parent / "static"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024

app = FastAPI(title="Jev OCR Demo")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/config")
def config() -> dict:
    return {"mode": "jev" if jev_enabled() else "mock", "default_categories": DEFAULT_CATEGORIES}


def _parse_categories(raw: str | None) -> dict[str, str] | None:
    if not raw:
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(400, f"categories must be JSON: {exc}") from exc
    if not isinstance(parsed, dict) or len(parsed) < 2:
        raise HTTPException(400, "Provide at least two categories as {label: description}.")
    return {str(k).strip(): str(v or "").strip() for k, v in parsed.items() if str(k).strip()}


@app.post("/api/process")
async def process(file: UploadFile = File(...), categories: str | None = Form(None)) -> dict:
    data = await file.read()
    if not data:
        raise HTTPException(400, "The uploaded file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "File is larger than 20 MB.")
    filename = file.filename or "document"
    category_map = _parse_categories(categories)

    try:
        ocr = ocr_document(data, filename)
    except UnsupportedDocumentError as exc:
        raise HTTPException(415, str(exc)) from exc
    except TesseractMissingError as exc:
        raise HTTPException(500, str(exc)) from exc
    if not ocr.text.strip():
        raise HTTPException(422, "OCR found no text in this document.")

    try:
        classification = classify_text(ocr.text, filename, category_map)
    except TypeSafeError as exc:
        raise HTTPException(502, f"Jev request failed: {exc}") from exc

    return {
        "filename": filename,
        "ocr": {"engine": ocr.engine, "duration_ms": ocr.duration_ms, "page_count": len(ocr.pages), "text": ocr.text},
        "classification": classification,
    }
