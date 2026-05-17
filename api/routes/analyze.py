"""
api/routes/analyze.py
─────────────────────
Full document processing pipeline: classify + embed + LLM analyze.

POST /analyze/document — the main endpoint users call.
  1. Classify the document category (fast, local model)
  2. Generate embedding and store in vector index (fast, local model)
  3. Run LLM analysis for deep insights (slower, API call)
  4. Return everything in one response
"""

import logging
from fastapi import APIRouter, Request, HTTPException

from api.models import TextRequest, DocumentResult, ClassificationResult, LLMAnalysis
from ml.llm_analyzer import analyze_document

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/document", response_model=DocumentResult)
async def analyze_full(body: TextRequest, request: Request):
    """
    Full analysis pipeline for a document:
      classify → embed → LLM analyze → store → return results
    """
    text = body.text
    classifier = request.app.state.classifier
    embedding_model = request.app.state.embedding_model
    vector_store = request.app.state.vector_store

    # Step 1: Classify
    if classifier.is_trained:
        classification_raw = classifier.predict(text)
        category = classification_raw["category"]
    else:
        logger.warning("Classifier not trained — skipping classification step.")
        classification_raw = {
            "category": "unknown",
            "confidence": 0.0,
            "all_scores": {},
        }
        category = "unknown"

    classification = ClassificationResult(
        **classification_raw,
        text_length=len(text),
    )

    # Step 2: Embed and store
    embedding = embedding_model.embed(text)[0]  # shape: (384,)
    doc_id = vector_store.add(
        text=text,
        embedding=embedding,
        metadata={
            "category": category,
            "filename": body.filename,
            "text_length": len(text),
        },
    )

    # Step 3: LLM analysis
    logger.info(f"Running LLM analysis on doc_id={doc_id}")
    raw_analysis = analyze_document(text)
    analysis = LLMAnalysis(**raw_analysis)

    return DocumentResult(
        doc_id=doc_id,
        classification=classification,
        analysis=analysis,
        filename=body.filename,
    )
