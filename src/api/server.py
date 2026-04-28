"""
FastAPI RAG server.
Endpoints:
  POST /ingest      — upload PDF/image/CSV → index into FAISS
  POST /query       — ask a question → get grounded answer
  GET  /health      — server status
  GET  /documents   — list indexed documents
"""
import io, os
from contextlib import asynccontextmanager
from typing import List

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image

from src.ingestion import load_pdf, extract_tables_from_pdf, process_image_file, process_csv_file, chunk_documents
from src.embeddings import BGEEmbeddings, FAISSVectorStore
from src.retrieval import CrossEncoderReranker, HybridRetriever
from src.generation import RAGGenerator
from src.utils import get_logger
from .schemas import QueryRequest, QueryResponse, IngestResponse, HealthResponse, SourceDoc

logger = get_logger(__name__)

# Global state
_embeddings: BGEEmbeddings    = None
_vector_store: FAISSVectorStore = None
_retriever: HybridRetriever   = None
_generator: RAGGenerator      = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _embeddings, _vector_store, _retriever, _generator
    logger.info("Initializing RAG system...")

    _embeddings   = BGEEmbeddings()
    _vector_store = FAISSVectorStore(dimension=_embeddings.dimension)
    reranker      = CrossEncoderReranker()
    _retriever    = HybridRetriever(_vector_store, _embeddings, reranker)
    _generator    = RAGGenerator(use_4bit=True)

    logger.info("RAG system ready.")
    yield
    logger.info("Shutting down.")


app = FastAPI(
    title="Multi-Modal RAG System",
    description="Upload PDFs, images, and tables — ask questions, get grounded answers.",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.get("/health", response_model=HealthResponse)
async def health():
    return HealthResponse(
        status="ok",
        documents_indexed=_vector_store.total_documents if _vector_store else 0,
        model_loaded=_generator is not None,
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest(file: UploadFile = File(...)):
    """Upload a file and index it into the RAG system."""
    contents  = await file.read()
    filename  = file.filename
    ext       = filename.rsplit(".", 1)[-1].lower()
    tmp_path  = f"/tmp/{filename}"

    with open(tmp_path, "wb") as f:
        f.write(contents)

    try:
        if ext == "pdf":
            docs  = load_pdf(tmp_path, extract_images=True)
            docs += extract_tables_from_pdf(tmp_path)
        elif ext in ("png", "jpg", "jpeg"):
            docs = [process_image_file(tmp_path)]
        elif ext == "csv":
            docs = [process_csv_file(tmp_path)]
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported file type: {ext}")

        chunks     = chunk_documents(docs)
        embeddings = _embeddings.embed_documents([c.content for c in chunks])
        _vector_store.add_documents(chunks, embeddings)

        return IngestResponse(
            status="success",
            documents_indexed=_vector_store.total_documents,
            chunks_created=len(chunks),
            filename=filename,
        )
    finally:
        os.remove(tmp_path)


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """Ask a question — retrieve context and generate a grounded answer."""
    if _vector_store.total_documents == 0:
        raise HTTPException(status_code=400, detail="No documents indexed yet. Use /ingest first.")

    retrieved = _retriever.retrieve(request.query)
    result    = _generator.generate(
        request.query, retrieved,
        max_new_tokens=request.max_new_tokens,
        temperature=request.temperature,
    )

    retrieved_docs = [
        SourceDoc(content=doc.content[:300], doc_type=doc.doc_type,
                  source=doc.source, page=doc.page, score=round(score, 4))
        for doc, score in retrieved
    ]

    return QueryResponse(
        answer=result["answer"],
        sources=result["sources"],
        retrieved_docs=retrieved_docs,
        latency_ms=result["latency_ms"],
        tokens_generated=result["tokens_generated"],
    )


@app.get("/documents")
async def list_documents():
    if not _vector_store:
        return {"documents": [], "total": 0}
    sources = list({doc.source for doc in _vector_store.documents})
    return {"documents": sources, "total": _vector_store.total_documents}
