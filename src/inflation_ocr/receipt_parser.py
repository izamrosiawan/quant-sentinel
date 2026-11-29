from pathlib import Path
import re
from typing import Any

SKIP_KEYWORDS = {
    "subtotal",
    "sub total",
    "tax",
    "ppn",
    "total",
    "change",
    "tunai",
    "kembali",
    "cash",
    "discount",
}

LINE_PRICE_RE = re.compile(r"^(.+?)\s+([0-9][0-9.,]*)\s*$")


def parse_receipt_text(ocr_text: str) -> list[dict[str, Any]]:
    """Parse line-item names and prices from OCR receipt text."""
    items: list[dict[str, Any]] = []
    for raw_line in ocr_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        match = LINE_PRICE_RE.match(line)
        if not match:
            continue

        item_name = match.group(1).strip()
        lower_name = item_name.lower()
        if any(k in lower_name for k in SKIP_KEYWORDS):
            continue
        # Skip standalone date-like lines such as 2026-11-10.
        if re.fullmatch(r"[\d\-/:.]+", item_name):
            continue

        raw_price = match.group(2).replace(",", "")
        try:
            price = float(raw_price)
        except ValueError:
            continue

        if price <= 0:
            continue

        items.append({"item": item_name, "price": round(price, 2)})

    return items


def extract_text_from_image(image_path: str | Path) -> str:
    """Extract raw text from a receipt image using pytesseract when installed."""
    try:
        import pytesseract
        from PIL import Image
    except ImportError as exc:
        raise RuntimeError(
            "pytesseract and Pillow are required for image OCR; paste receipt text directly as fallback."
        ) from exc

    return pytesseract.image_to_string(Image.open(image_path))
