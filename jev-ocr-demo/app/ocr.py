"""Step 1: turn an uploaded document (image or PDF) into plain text with Tesseract OCR."""

import io
import time
from dataclasses import dataclass, field

import pypdfium2 as pdfium
import pytesseract
from PIL import Image, ImageOps

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp", ".gif"}
PDF_RENDER_SCALE = 300 / 72  # render PDF pages at 300 DPI, which Tesseract likes
MAX_PDF_PAGES = 10


class UnsupportedDocumentError(ValueError):
    pass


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

    pages = [_ocr_image(img, lang) for img in images]
    return OcrResult(
        text="\n\n".join(p for p in pages if p),
        pages=pages,
        duration_ms=round((time.perf_counter() - start) * 1000),
        engine=f"Tesseract {pytesseract.get_tesseract_version()}",
    )
