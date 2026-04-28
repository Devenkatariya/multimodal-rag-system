"""
PDF ingestion — extracts text, images, and tables from PDF files.
Uses PyMuPDF (fitz) for text/images and pdfplumber for tables.
"""
import os
import fitz  # PyMuPDF
import pdfplumber
from typing import List, Dict, Any
from dataclasses import dataclass, field
from src.utils import get_logger

logger = get_logger(__name__)


@dataclass
class Document:
    """Unified document chunk — can be text, table, or image description."""
    content: str
    doc_type: str          # "text" | "table" | "image"
    source: str            # filename
    page: int
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self):
        preview = self.content[:80].replace("\n", " ")
        return f"Document(type={self.doc_type}, page={self.page}, content='{preview}...')"


def extract_text_from_pdf(pdf_path: str) -> List[Document]:
    """Extract plain text from each page using PyMuPDF."""
    docs = []
    filename = os.path.basename(pdf_path)

    with fitz.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()
            if text and len(text) > 30:
                docs.append(Document(
                    content=text,
                    doc_type="text",
                    source=filename,
                    page=page_num,
                    metadata={"total_pages": len(pdf), "chars": len(text)},
                ))

    logger.info(f"Extracted {len(docs)} text blocks from '{filename}'")
    return docs


def extract_images_from_pdf(pdf_path: str, output_dir: str = "./data/extracted_images") -> List[Document]:
    """
    Extract embedded images from PDF, run OCR on them,
    and return image content as Documents.
    """
    os.makedirs(output_dir, exist_ok=True)
    docs = []
    filename = os.path.basename(pdf_path)

    try:
        from PIL import Image
        import pytesseract
        ocr_available = True
    except ImportError:
        logger.warning("pytesseract not available — skipping image OCR")
        ocr_available = False

    with fitz.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            image_list = page.get_images(full=True)
            for img_idx, img_info in enumerate(image_list):
                xref = img_info[0]
                base_img = pdf.extract_image(xref)
                img_bytes = base_img["image"]
                ext       = base_img["ext"]

                img_path = os.path.join(output_dir, f"{filename}_p{page_num}_img{img_idx}.{ext}")
                with open(img_path, "wb") as f:
                    f.write(img_bytes)

                # OCR the image
                if ocr_available:
                    try:
                        from PIL import Image as PILImage
                        import pytesseract
                        pil_img = PILImage.open(img_path)
                        ocr_text = pytesseract.image_to_string(pil_img).strip()
                        if ocr_text and len(ocr_text) > 20:
                            docs.append(Document(
                                content=f"[Image OCR — Page {page_num}]: {ocr_text}",
                                doc_type="image",
                                source=filename,
                                page=page_num,
                                metadata={"image_path": img_path, "img_idx": img_idx},
                            ))
                    except Exception as e:
                        logger.warning(f"OCR failed for image {img_path}: {e}")

    logger.info(f"Extracted {len(docs)} image documents from '{filename}'")
    return docs


def load_pdf(pdf_path: str, extract_images: bool = True) -> List[Document]:
    """Main entry point — load all content from a PDF."""
    docs = extract_text_from_pdf(pdf_path)
    if extract_images:
        docs += extract_images_from_pdf(pdf_path)
    return docs
