from pydantic import BaseModel
from typing import List, Optional

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    temperature: float = 0.1
    max_new_tokens: int = 512

class SourceDoc(BaseModel):
    content: str
    doc_type: str
    source: str
    page: int
    score: float

class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    retrieved_docs: List[SourceDoc]
    latency_ms: float
    tokens_generated: int

class IngestResponse(BaseModel):
    status: str
    documents_indexed: int
    chunks_created: int
    filename: str

class HealthResponse(BaseModel):
    status: str
    documents_indexed: int
    model_loaded: bool
