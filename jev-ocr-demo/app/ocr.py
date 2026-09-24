"""Step 1: turn an uploaded document (image or PDF) into plain text with Tesseract OCR."""

import io
import os
import shutil
import time
from dataclasses import dataclass, field

import pypdfium2 as pdfium
import pytesseract
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}
PDF_RENDER_SCALE = 300 / 72  # render PDF pages at 300 DPI, which Tesseract likes
MAX_PDF_PAGES = 10

# Where Tesseract usually lives when it is not on PATH (e.g. apps launched from the macOS Dock).
_TESSERACT_LOCATIONS = [
    "/opt/homebrew/bin/tesseract",  # Homebrew on Apple Silicon
    "/usr/local/bin/tesseract",  # Homebrew on Intel Macs
    "/opt/anaconda3/bin/tesseract",  # conda install -c conda-forge tesseract
    "/usr/bin/tesseract",
    r"C:\Program Files\Tesseract-OCR\tesseract.exe",
]


class UnsupportedDocumentError(ValueError):
    pass


class TesseractMissingError(RuntimeError):
    pass


def _find_tesseract() -> str | None:
    """Honour TESSERACT_CMD, then PATH, then common install locations."""
    explicit = os.environ.get("TESSERACT_CMD", "").strip()
    if explicit:
        return explicit
    return shutil.which("tesseract") or next((p for p in _TESSERACT_LOCATIONS if os.path.isfile(p)), None)


def _configure_tesseract() -> None:
    cmd = _find_tesseract()
    if cmd is None:
        raise TesseractMissingError(
            "Tesseract OCR is not installed or not on PATH. Install it (macOS: brew install tesseract) "
            "or set TESSERACT_CMD to the full path of the tesseract binary."
        )
    pytesseract.pytesseract.tesseract_cmd = cmd


@dataclass
class OcrResult:
    text: str
    pages: list[str] = field(default_factory=list)
    duration_ms: int = 0
    engine: str = ""


def _ocr_image(image: Image.Image, lang: str) -> str:
    image = ImageOps.exif_transpose(image).convert("L")  # grayscale improves accuracy on scans
    return pytesseract.image_to_string(image, lang=lang).strip()


def _pdf_pages(data: bytes) -> list[Image.Image]:
    pdf = pdfium.PdfDocument(data)
    try:
        return [pdf[i].render(scale=PDF_RENDER_SCALE).to_pil() for i in range(min(len(pdf), MAX_PDF_PAGES))]
    finally:
        pdf.close()


def ocr_document(data: bytes, filename: str, lang: str = "eng") -> OcrResult:
    """OCR every page of the document and return the combined text."""
    _configure_tesseract()
    start = time.perf_counter()
    name = filename.lower()
    if name.endswith(".pdf") or data[:5] == b"%PDF-":
        images = _pdf_pages(data)
    elif any(name.endswith(ext) for ext in IMAGE_EXTENSIONS):
        try:
            img = Image.open(io.BytesIO(data))
        except Exception as exc:
            raise UnsupportedDocumentError(f"Could not read image: {exc}") from exc
        images = [img]
    else:
        raise UnsupportedDocumentError("Upload a PDF or an image (PNG, JPG, TIFF, BMP, WEBP).")

    try:
        pages = [_ocr_image(img, lang) for img in images]
    except pytesseract.TesseractNotFoundError as exc:
        raise TesseractMissingError(f"Could not run Tesseract at {pytesseract.pytesseract.tesseract_cmd!r}: {exc}") from exc
    return OcrResult(
        text="\n\n".join(p for p in pages if p),
        pages=pages,
        duration_ms=round((time.perf_counter() - start) * 1000),
        engine=f"Tesseract {pytesseract.get_tesseract_version()}",
    )
