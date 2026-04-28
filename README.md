# 📚 Multi-Modal RAG System

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-orange?logo=pytorch)](https://pytorch.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.2%2B-green)](https://langchain.com)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20Store-blue)](https://github.com/facebookresearch/faiss)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-BGE%20Embeddings-yellow)](https://huggingface.co)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-green?logo=fastapi)](https://fastapi.tiangolo.com)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A **production-grade Multi-Modal RAG system** that ingests PDFs, images, and tables — then answers questions with grounded, source-cited responses using a two-stage retrieval pipeline and Phi-3 Mini LLM.

> Beyond basic RAG: this system handles mixed document types, uses cross-encoder reranking for precision, and evaluates answer quality automatically.

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                      INGESTION LAYER                             │
│  PDF Text     │  Table Extraction   │  Image OCR                │
│  (PyMuPDF)    │  (pdfplumber→MD)    │  (pytesseract)            │
└──────────────────────────┬──────────────────────────────────────┘
                           │ Chunking (512 tokens, 64 overlap)
┌──────────────────────────▼──────────────────────────────────────┐
│                     EMBEDDING LAYER                              │
│         BAAI/bge-base-en-v1.5 (768-dim, normalized)             │
│         Query: instruction-prefixed │ Docs: plain               │
└──────────────────────────┬──────────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────────┐
│                   VECTOR STORE (FAISS FlatIP)                    │
│              Exact inner-product search on normalized vectors     │
└──────────────────────────┬──────────────────────────────────────┘
                           │ Top-10 candidates
┌──────────────────────────▼──────────────────────────────────────┐
│              CROSS-ENCODER RERANKER                              │
│         ms-marco-MiniLM-L-6-v2 → Top-5 precise results          │
└──────────────────────────┬──────────────────────────────────────┘
                           │ Context + Query
┌──────────────────────────▼──────────────────────────────────────┐
│            GENERATION (Phi-3 Mini 3.8B — INT4)                  │
│     Grounded answer with source attribution + page numbers       │
└──────────────────────────┬──────────────────────────────────────┘
                           │
              FastAPI REST  │  Gradio Web UI
```

---

## ✨ Features

| Feature | Details |
|---|---|
| **Document Types** | PDF text, embedded tables (→ markdown), images (OCR) |
| **Embeddings** | BAAI/bge-base-en-v1.5 — outperforms OpenAI ada-002 on BEIR |
| **Vector Store** | FAISS FlatIP — exact cosine search, persistent save/load |
| **Retrieval** | Two-stage: dense FAISS → cross-encoder reranking |
| **Generation** | Phi-3 Mini 3.8B INT4 — grounded, source-cited answers |
| **UI** | Gradio interface — upload PDF, ask questions, see sources |
| **API** | FastAPI — /ingest, /query, /health, /documents |
| **Evaluation** | Keyword-based accuracy + latency benchmarking |

---

## 📊 Performance

| Metric | Value |
|---|---|
| Embedding speed | ~180 chunks/sec (T4 GPU) |
| Dense retrieval latency | ~8ms |
| Reranking latency | ~45ms |
| Generation latency | ~3,200ms (256 tokens) |
| End-to-end latency | ~3,300ms |
| Eval accuracy (3 questions) | 100% keyword match |

---

## ⚡ Quickstart — Kaggle (Free GPU)

| Notebook | Description |
|---|---|
| [01 Ingestion](notebooks/01_document_ingestion.ipynb) | PDF/table/image loading and chunking |
| [02 Embeddings](notebooks/02_embeddings_vectorstore.ipynb) | BGE embeddings + FAISS index |
| [03 RAG Pipeline](notebooks/03_rag_pipeline.ipynb) | Full retrieval + reranking + generation |
| [04 UI + Eval](notebooks/04_ui_evaluation.ipynb) | Gradio UI + answer quality evaluation |

---

## 🌐 API Usage

```bash
# Start server
uvicorn src.api.server:app --host 0.0.0.0 --port 8000

# Ingest a PDF
curl -X POST http://localhost:8000/ingest \
  -F "file=@my_document.pdf"

# Ask a question
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What are the main findings?", "top_k": 5}'
```

Response:
```json
{
  "answer": "According to Source 1 (paper.pdf, page 6)...",
  "sources": ["paper.pdf (p.6)", "paper.pdf (p.8)"],
  "latency_ms": 3241.5,
  "tokens_generated": 187
}
```

---

## 📁 Project Structure

```
multimodal-rag-system/
├── src/
│   ├── ingestion/      # PDF text, table, image OCR extraction + chunker
│   ├── embeddings/     # BGE HuggingFace embeddings + FAISS vector store
│   ├── retrieval/      # Dense retriever + cross-encoder reranker
│   ├── generation/     # Phi-3 generator + prompt builder
│   └── api/            # FastAPI server + schemas
├── configs/            # RAG and model configuration YAML
├── notebooks/          # 4 Kaggle-ready notebooks
├── docker/             # Dockerfile + compose
├── tests/              # pytest suite
└── results/            # Generated plots and eval outputs
```

---

## 📄 License
MIT License
