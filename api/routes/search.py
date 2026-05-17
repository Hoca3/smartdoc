"""
api/routes/search.py
────────────────────
Semantic similarity search over stored documents.

POST /search/similar — find documents semantically similar to a query.
"""

import logging
from fastapi import APIRouter, Request

from api.models import SearchRequest, SearchResult, SimilarDocument

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/similar", response_model=SearchResult)
async def find_similar(body: SearchRequest, request: Request):
    """
    Find documents semantically similar to the query text.

    HOW it works:
      1. Embed the query text using the same model used to store documents
      2. Ask FAISS to find the nearest stored vectors (cosine similarity)
      3. Return the matching document metadata + similarity score

    Similarity scores range from 0 (unrelated) to 1 (nearly identical).
    Scores above 0.7 typically indicate strong topical overlap.
    """
    embedding_model = request.app.state.embedding_model
    vector_store = request.app.state.vector_store

    query_embedding = embedding_model.embed(body.query_text)[0]
    raw_results = vector_store.search(query_embedding, top_k=body.top_k)

    results = [
        SimilarDocument(
            id=r["id"],
            similarity=r["similarity"],
            snippet=r["snippet"],
            category=r.get("category"),
            filename=r.get("filename"),
        )
        for r in raw_results
    ]

    return SearchResult(results=results, total_found=len(results))
