"""
ml/embeddings.py
────────────────
Semantic embeddings using sentence-transformers + FAISS vector search.

WHY embeddings?
  TF-IDF treats words as isolated tokens. It can't know that
  "automobile" and "car" mean the same thing, or that
  "the defendant argued" is legally similar to "the plaintiff contended".

  Sentence embeddings fix this: they map text to a point in a
  high-dimensional vector space where *similar meaning = nearby point*.
  We use all-MiniLM-L6-v2, a 22M-parameter model that runs fast on
  CPU and produces 384-dimensional vectors.

HOW semantic search works:
  1. User uploads Document A → embed → store in FAISS index
  2. User uploads Document B → embed → query FAISS with B's vector
  3. FAISS returns the nearest stored vectors by cosine distance
  4. We return the documents that "live nearby" in embedding space

FAISS (Facebook AI Similarity Search):
  An extremely fast library for finding nearest neighbours among
  millions of vectors. We use the flat (exact) index — fine for
  small corpora. For >100k docs, switch to IndexIVFFlat.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np

from config.settings import settings

logger = logging.getLogger(__name__)


class EmbeddingModel:
    """Lazy-loaded sentence-transformers model."""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or settings.embedding_model
        self._model = None  # lazy load — only download on first use

    @property
    def model(self):
        """Load the model the first time it's needed."""
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                logger.info(f"Loading embedding model: {self.model_name}")
                self._model = SentenceTransformer(self.model_name)
            except ImportError:
                raise ImportError(
                    "sentence-transformers not installed. Run: pip install sentence-transformers"
                )
        return self._model

    def embed(self, texts: list[str] | str) -> np.ndarray:
        """
        Convert one or more texts into embedding vectors.

        Parameters
        ----------
        texts : a single string or a list of strings

        Returns
        -------
        np.ndarray of shape (n_texts, embedding_dim)
            For a single text: shape (1, 384) for MiniLM-L6-v2
        """
        if isinstance(texts, str):
            texts = [texts]

        # show_progress_bar=False keeps server logs clean
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,   # L2-normalize → cosine similarity = dot product
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return embeddings


class VectorStore:
    """
    FAISS-backed vector store for document similarity search.

    Stores:
      - Embedding vectors (in FAISS index for fast search)
      - Document metadata (id, text snippet, category) in a Python list

    In production you'd use a database like Chroma, Pinecone, or Weaviate.
    For a portfolio project, FAISS + JSON works fine and is dependency-light.
    """

    def __init__(self, embedding_dim: int = 384):
        self.embedding_dim = embedding_dim
        self._index = None          # FAISS index (lazy init)
        self.documents: list[dict] = []   # parallel list: doc[i] matches index vector i

    def _get_index(self):
        """Initialise FAISS flat index on first use."""
        if self._index is None:
            try:
                import faiss
                # IndexFlatIP = Inner Product index.
                # Since embeddings are L2-normalised, dot product = cosine similarity.
                self._index = faiss.IndexFlatIP(self.embedding_dim)
            except ImportError:
                raise ImportError(
                    "faiss-cpu not installed. Run: pip install faiss-cpu"
                )
        return self._index

    def add(self, text: str, embedding: np.ndarray, metadata: dict) -> int:
        """
        Add a document to the store.

        Parameters
        ----------
        text      : original document text (stored for display)
        embedding : 1D float32 numpy array of length embedding_dim
        metadata  : arbitrary dict (category, filename, timestamp, etc.)

        Returns
        -------
        doc_id : integer index of this document in the store
        """
        index = self._get_index()
        vector = embedding.astype(np.float32).reshape(1, -1)
        index.add(vector)

        doc_id = len(self.documents)
        self.documents.append({
            "id": doc_id,
            "snippet": text[:300],   # store first 300 chars as preview
            **metadata,
        })
        return doc_id

    def search(self, query_embedding: np.ndarray, top_k: int = 5) -> list[dict]:
        """
        Find the top_k most similar documents to the query embedding.

        Returns
        -------
        List of dicts, each with similarity score + document metadata.
        Sorted by similarity (highest first).
        """
        index = self._get_index()
        if index.ntotal == 0:
            return []

        top_k = min(top_k, index.ntotal)
        query = query_embedding.astype(np.float32).reshape(1, -1)

        # D = distances (cosine similarity scores), I = indices
        distances, indices = index.search(query, top_k)

        results = []
        for score, idx in zip(distances[0], indices[0]):
            if idx == -1:  # FAISS returns -1 for empty slots
                continue
            result = {**self.documents[idx], "similarity": round(float(score), 4)}
            results.append(result)

        return results

    def save(self, dir_path: str = "data/models") -> None:
        """Save index and document list to disk."""
        import faiss
        import json

        path = Path(dir_path)
        path.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._get_index(), str(path / "vectors.faiss"))
        with open(path / "documents.json", "w") as f:
            json.dump(self.documents, f, indent=2)
        logger.info(f"VectorStore saved to {dir_path}/")

    @classmethod
    def load(cls, dir_path: str = "data/models", embedding_dim: int = 384) -> "VectorStore":
        """Load a previously saved VectorStore."""
        import faiss
        import json

        path = Path(dir_path)
        instance = cls(embedding_dim=embedding_dim)
        index_file = path / "vectors.faiss"
        docs_file = path / "documents.json"

        if index_file.exists():
            instance._index = faiss.read_index(str(index_file))
        if docs_file.exists():
            with open(docs_file) as f:
                instance.documents = json.load(f)

        logger.info(f"VectorStore loaded: {instance._get_index().ntotal} vectors")
        return instance
