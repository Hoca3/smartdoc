"""
api/main.py
───────────
FastAPI application — the heart of the backend.

HOW FastAPI works:
  - You define routes with decorators (@app.post, @app.get)
  - FastAPI automatically validates request/response using Pydantic models
  - Visit /docs when the server is running to see interactive API documentation

LIFESPAN pattern:
  We use FastAPI's lifespan context manager to load ML models ONCE at startup,
  not on every request. Loading a model takes ~1 second; if we did it per-request,
  the API would be unusably slow.
  Models are stored in app.state so all routes can access them.

Run with:
  uvicorn api.main:app --reload --port 8000
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import classify, analyze, search
from ml.classifier import DocumentClassifier
from ml.embeddings import EmbeddingModel, VectorStore
from config.settings import settings

logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Code before 'yield' runs at startup.
    Code after 'yield' runs at shutdown.
    This is where we load heavy ML models — once, not per-request.
    """
    logger.info("🚀 SmartDoc API starting up...")

    # Try to load the trained classifier from disk.
    # If it doesn't exist yet (first run), create an untrained instance.
    try:
        app.state.classifier = DocumentClassifier.load()
        logger.info("✅ Classifier loaded from disk")
    except FileNotFoundError:
        logger.warning("⚠️  No saved classifier found. Run the training notebook to create one.")
        app.state.classifier = DocumentClassifier()

    # Load the sentence-transformer embedding model (downloads ~80MB on first run)
    app.state.embedding_model = EmbeddingModel()
    logger.info("✅ Embedding model initialised")

    # Load the vector store (or create a fresh empty one)
    try:
        app.state.vector_store = VectorStore.load()
        logger.info(f"✅ Vector store loaded ({len(app.state.vector_store.documents)} docs)")
    except Exception:
        app.state.vector_store = VectorStore()
        logger.info("✅ Fresh vector store created")

    yield  # ← API is live and serving requests here

    logger.info("SmartDoc API shutting down. Saving vector store...")
    app.state.vector_store.save()


# ── App Creation ──────────────────────────────────────────────────────────────

app = FastAPI(
    title="SmartDoc API",
    description="AI-powered document classification, analysis, and semantic search.",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS: allow the Streamlit frontend (running on port 8501) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:8501", "http://127.0.0.1:8501"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register route modules (defined in api/routes/)
app.include_router(classify.router, prefix="/classify", tags=["Classification"])
app.include_router(analyze.router, prefix="/analyze", tags=["LLM Analysis"])
app.include_router(search.router, prefix="/search", tags=["Semantic Search"])


@app.get("/health", tags=["Health"])
async def health_check():
    """Quick check that the API and its models are ready."""
    return {
        "status": "ok",
        "classifier_loaded": app.state.classifier.is_trained,
        "vector_store_size": len(app.state.vector_store.documents),
        "llm_provider": settings.llm_provider,
    }


@app.get("/", tags=["Info"])
async def root():
    return {
        "message": "SmartDoc API is running.",
        "docs": "/docs",
        "health": "/health",
    }
