"""Generate a few synthetic scanned-looking documents to try the demo with."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

HERE = Path(__file__).parent

DOCS = {
    "invoice.png": [
        "ACME SUPPLIES LTD", "", "INVOICE", "Invoice No: INV-2026-0142", "Invoice Date: 2026-09-01",
        "Due Date: 2026-09-30", "", "Bill To: Jane Doe, 12 High Street, Springfield", "",
        "Description                 Qty    Amount", "Printer paper (A4)          10     $45.00",
        "Toner cartridge              2    $120.00", "", "Subtotal: $165.00", "Tax (10%): $16.50",
        "Amount Due: $181.50", "", "Payment terms: Net 30. Please pay by bank transfer.",
    ],
    "resume.png": [
        "JOHN SMITH", "john.smith@example.com  |  555-123-4567", "", "EXPERIENCE",
        "Senior Software Engineer, Globex Corp (2021 - present)", "- Built data pipelines in Python",
        "Software Engineer, Initech (2017 - 2021)", "", "EDUCATION", "BSc Computer Science, State University",
        "", "SKILLS", "Python, SQL, Docker, Kubernetes", "", "References available on request.",
    ],
    "letter.pdf": [
        "Springfield Library", "3 Market Road", "", "22 September 2026", "", "Dear Member,", "",
        "Thank you for being part of our community. We are pleased to", "let you know that the reading room",
        "will reopen next month with longer opening hours.", "", "Yours sincerely,", "The Library Team",
    ],
}


def _font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


def render(lines: list[str]) -> Image.Image:
    font = _font(30)
    img = Image.new("L", (1275, 1650), 250)  # US letter at 150 DPI, off-white like a scan
    draw = ImageDraw.Draw(img)
    for i, line in enumerate(lines):
        draw.text((90, 100 + i * 48), line, fill=20, font=font)
    return img.rotate(0.6, fillcolor=250).filter(ImageFilter.GaussianBlur(0.6))


if __name__ == "__main__":
    for name, lines in DOCS.items():
        render(lines).save(HERE / name, **({"resolution": 150} if name.endswith(".pdf") else {}))
        print("wrote", HERE / name)
