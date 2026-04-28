"""
Standalone image processing — handles JPG/PNG uploads directly.
Runs OCR and returns a Document.
"""
from PIL import Image
from .pdf_loader import Document
from src.utils import get_logger
import os

logger = get_logger(__name__)


def process_image_file(image_path: str) -> Document:
    """Run OCR on a standalone image file and return a Document."""
    filename = os.path.basename(image_path)
    try:
        import pytesseract
        img = Image.open(image_path).convert("RGB")
        text = pytesseract.image_to_string(img).strip()
        content = text if text else f"[Image file: {filename} — no text detected via OCR]"
    except Exception as e:
        logger.warning(f"OCR failed for {image_path}: {e}")
        content = f"[Image file: {filename}]"

    return Document(
        content=content,
        doc_type="image",
        source=filename,
        page=1,
        metadata={"image_path": image_path},
    )


def process_csv_file(csv_path: str) -> Document:
    """Load a CSV file and convert to markdown Document."""
    import pandas as pd
    filename = os.path.basename(csv_path)
    df = pd.read_csv(csv_path)
    md = df.head(50).to_markdown(index=False)
    return Document(
        content=f"[CSV Table: {filename}]:\n{md}",
        doc_type="table",
        source=filename,
        page=1,
        metadata={"rows": len(df), "cols": len(df.columns)},
    )
