"""
Table extraction from PDFs using pdfplumber.
Converts tables to markdown format for embedding.
"""
import pdfplumber
import pandas as pd
from typing import List
from .pdf_loader import Document
from src.utils import get_logger
import os

logger = get_logger(__name__)


def table_to_markdown(table: list) -> str:
    """Convert pdfplumber table (list of lists) to markdown string."""
    if not table or not table[0]:
        return ""
    df = pd.DataFrame(table[1:], columns=table[0])
    return df.to_markdown(index=False)


def extract_tables_from_pdf(pdf_path: str) -> List[Document]:
    """Extract all tables from a PDF, convert to markdown Documents."""
    docs = []
    filename = os.path.basename(pdf_path)

    try:
        with pdfplumber.open(pdf_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                tables = page.extract_tables()
                for t_idx, table in enumerate(tables):
                    if not table:
                        continue
                    md = table_to_markdown(table)
                    if md and len(md) > 20:
                        docs.append(Document(
                            content=f"[Table {t_idx+1} — Page {page_num}]:\n{md}",
                            doc_type="table",
                            source=filename,
                            page=page_num,
                            metadata={"table_idx": t_idx, "rows": len(table)},
                        ))
    except Exception as e:
        logger.warning(f"Table extraction failed for {filename}: {e}")

    logger.info(f"Extracted {len(docs)} tables from '{filename}'")
    return docs
