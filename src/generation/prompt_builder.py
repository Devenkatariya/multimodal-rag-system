"""
Prompt builder — assembles context + query into the final LLM prompt.
Uses Phi-3 chat format with source attribution instructions.
"""
from typing import List, Tuple
from src.ingestion.pdf_loader import Document


SYSTEM_PROMPT = """You are a precise and helpful AI assistant that answers questions based on provided documents.

Rules:
1. Answer ONLY based on the context provided below.
2. If the context does not contain enough information, say: "I cannot find this information in the provided documents."
3. Always mention which document and page your answer comes from.
4. For tables, reference the table number and page.
5. Be concise and factual."""


def build_context_string(retrieved_docs: List[Tuple[Document, float]]) -> str:
    """Format retrieved documents into a context block for the LLM."""
    context_parts = []
    for i, (doc, score) in enumerate(retrieved_docs, start=1):
        type_label = {"text": "Text", "table": "Table", "image": "Image/OCR"}[doc.doc_type]
        context_parts.append(
            f"[Source {i} | {type_label} | File: {doc.source} | Page: {doc.page} | Score: {score:.3f}]\n"
            f"{doc.content}"
        )
    return "\n\n---\n\n".join(context_parts)


def build_phi3_prompt(query: str, retrieved_docs: List[Tuple[Document, float]]) -> str:
    """Build a complete Phi-3 formatted prompt with context and query."""
    context = build_context_string(retrieved_docs)
    return (
        f"<|system|>\n{SYSTEM_PROMPT}\n<|end|>\n"
        f"<|user|>\n"
        f"CONTEXT:\n{context}\n\n"
        f"QUESTION: {query}\n"
        f"<|end|>\n"
        f"<|assistant|>"
    )
