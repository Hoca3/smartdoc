"""
api/models.py
─────────────
Pydantic models for API request/response validation.

WHY Pydantic?
  FastAPI uses Pydantic to:
  1. Validate incoming request data (wrong types → clear 422 error, not a crash)
  2. Serialise response data (Python dicts → JSON)
  3. Generate OpenAPI documentation automatically (visible at /docs)

  Defining schemas explicitly also makes the API's contract clear to
  anyone reading the code or the /docs page.
"""

from pydantic import BaseModel, Field
from typing import Optional


# ── Request models ────────────────────────────────────────────────────────────

class TextRequest(BaseModel):
    """Used for endpoints that accept raw text."""
    text: str = Field(..., min_length=10, max_length=100_000, description="Document text to process")
    filename: Optional[str] = Field(default=None, description="Original filename (for display)")


class SearchRequest(BaseModel):
    """Query for semantic similarity search."""
    query_text: str = Field(..., min_length=5, max_length=10_000)
    top_k: int = Field(default=5, ge=1, le=20, description="Number of similar documents to return")


# ── Response models ───────────────────────────────────────────────────────────

class ClassificationResult(BaseModel):
    """Response from the /classify endpoint."""
    category: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    all_scores: dict[str, float]
    text_length: int


class LLMAnalysis(BaseModel):
    """Response from the /analyze endpoint."""
    summary: str
    key_topics: list[str]
    tone: str
    insights: list[str]
    flags: list[str]
    word_count_estimate: int
    readability: str
    llm_used: str


class DocumentResult(BaseModel):
    """Combined result: classification + LLM analysis + embedding stored."""
    doc_id: int
    classification: ClassificationResult
    analysis: LLMAnalysis
    filename: Optional[str] = None


class SimilarDocument(BaseModel):
    """One result in a similarity search."""
    id: int
    similarity: float
    snippet: str
    category: Optional[str] = None
    filename: Optional[str] = None


class SearchResult(BaseModel):
    """Response from the /search endpoint."""
    results: list[SimilarDocument]
    total_found: int


class HealthResponse(BaseModel):
    """Response from the /health endpoint."""
    status: str
    classifier_loaded: bool
    vector_store_size: int
    llm_provider: str
