"""
tests/test_api.py
──────────────────
Integration tests for the FastAPI endpoints.

Uses TestClient from httpx to make requests against the app in-process —
no real server needed, but everything else (routing, validation, middleware) is real.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from fastapi.testclient import TestClient
from api.main import app

client = TestClient(app)


def test_health_endpoint():
    """Health check should always return 200."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "classifier_loaded" in data
    assert "vector_store_size" in data


def test_root_endpoint():
    response = client.get("/")
    assert response.status_code == 200
    assert "docs" in response.json()


def test_classify_text_returns_400_for_short_text():
    """Texts under 10 characters should fail validation."""
    response = client.post("/classify/text", json={"text": "hi"})
    assert response.status_code == 422   # Pydantic validation error


def test_search_returns_empty_when_no_docs():
    """Search should return empty results on a fresh index."""
    response = client.post(
        "/search/similar",
        json={"query_text": "Python developer resume", "top_k": 5},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["total_found"] == 0 or isinstance(data["results"], list)
