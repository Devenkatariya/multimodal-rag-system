"""Tests for API schemas and endpoint structure."""
import pytest
from src.api.schemas import QueryRequest, IngestResponse, HealthResponse


def test_query_request_defaults():
    req = QueryRequest(query="What is RAG?")
    assert req.top_k == 5
    assert req.temperature == 0.1
    assert req.max_new_tokens == 512


def test_ingest_response():
    resp = IngestResponse(
        status="success",
        documents_indexed=42,
        chunks_created=10,
        filename="test.pdf",
    )
    assert resp.status == "success"
    assert resp.documents_indexed == 42


def test_health_response():
    resp = HealthResponse(status="ok", documents_indexed=0, model_loaded=False)
    assert resp.status == "ok"
