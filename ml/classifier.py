"""
ml/classifier.py
────────────────
Document category classifier using TF-IDF features + Linear SVM.

WHY TF-IDF + SVM for a portfolio project?
  - TF-IDF (Term Frequency–Inverse Document Frequency):
      Converts text into numbers by measuring how important each word is
      to a document relative to the whole corpus. Common words like "the"
      get low weight; rare, distinctive words like "plaintiff" (legal)
      or "quarterly earnings" (finance) get high weight.

  - LinearSVC (Support Vector Machine):
      Draws a hyperplane to separate categories in the TF-IDF space.
      It's fast, interpretable, and works very well on text with TF-IDF.
      For small-to-medium datasets (<100k docs) it often outperforms
      neural classifiers while being 100x faster to train.

  This is exactly the pipeline you'd see at many companies for
  document routing, support ticket triage, or content moderation.

HOW to use:
  # Training (run once):
  clf = DocumentClassifier()
  clf.train(texts, labels)
  clf.save()

  # Inference (every request):
  clf = DocumentClassifier.load()
  result = clf.predict("Your document text here")
"""

import logging
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import classification_report, accuracy_score

from ml.preprocessor import preprocess_text
from config.settings import settings

logger = logging.getLogger(__name__)


class DocumentClassifier:
    """
    Wraps a sklearn Pipeline (TF-IDF → LinearSVC) with convenient
    train / predict / save / load methods.

    The Pipeline is a sklearn concept that chains preprocessing +
    model steps so they always run in the correct order. It also
    prevents data leakage — the TF-IDF vocabulary is fit only on
    training data, never on validation/test data.
    """

    def __init__(self):
        # TfidfVectorizer settings explained:
        #   ngram_range=(1,2): use single words AND two-word phrases
        #     e.g. "machine learning" as one feature, not just "machine" and "learning"
        #   max_features=50000: keep only the 50k most frequent n-grams
        #   sublinear_tf=True: apply log to term frequencies (reduces impact of very common words)
        #   min_df=2: ignore terms that appear in fewer than 2 documents (noise reduction)
        self.pipeline = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=50_000,
                    sublinear_tf=True,
                    min_df=2,
                    strip_accents="unicode",
                    analyzer="word",
                ),
            ),
            (
                "classifier",
                # CalibratedClassifierCV wraps LinearSVC to add probability estimates.
                # LinearSVC alone can't output probabilities — the calibration layer
                # uses cross-validation to learn the mapping from scores to probs.
                CalibratedClassifierCV(
                    LinearSVC(
                        C=1.0,           # regularisation strength (higher = fit training data more tightly)
                        max_iter=2000,
                        class_weight="balanced",  # handle imbalanced categories automatically
                    ),
                    cv=5,
                ),
            ),
        ])
        self.categories: list[str] = settings.document_categories
        self.is_trained: bool = False

    def train(self, texts: list[str], labels: list[str]) -> dict:
        """
        Train the classifier on labelled text documents.

        Parameters
        ----------
        texts  : list of raw document texts
        labels : list of category strings (must match settings.document_categories)

        Returns a dict with training metrics.
        """
        logger.info(f"Training classifier on {len(texts)} documents, {len(set(labels))} categories")

        # Preprocess every text before fitting TF-IDF
        cleaned = [preprocess_text(t) for t in texts]

        # .fit() on a Pipeline calls each step's fit() in sequence:
        # 1. TfidfVectorizer.fit_transform(cleaned) — learns vocabulary
        # 2. LinearSVC.fit(tfidf_matrix, labels) — learns decision boundaries
        self.pipeline.fit(cleaned, labels)
        self.is_trained = True
        self.categories = sorted(set(labels))

        # Evaluate on training data (optimistic — use a held-out set in real projects)
        train_preds = self.pipeline.predict(cleaned)
        metrics = {
            "train_accuracy": float(accuracy_score(labels, train_preds)),
            "num_samples": len(texts),
            "categories": self.categories,
        }
        logger.info(f"Training complete. Accuracy: {metrics['train_accuracy']:.3f}")
        return metrics

    def predict(self, text: str) -> dict:
        """
        Classify a single document.

        Returns
        -------
        {
            "category":    "resume",
            "confidence":  0.87,
            "all_scores":  {"resume": 0.87, "email": 0.05, ...}
        }
        """
        if not self.is_trained:
            raise RuntimeError("Model not trained. Call .train() or .load() first.")

        cleaned = preprocess_text(text)
        # predict_proba returns probabilities for each class
        probabilities = self.pipeline.predict_proba([cleaned])[0]

        # Map class labels to their probabilities
        scores = dict(zip(self.pipeline.classes_, probabilities.tolist()))
        top_category = max(scores, key=scores.get)

        return {
            "category": top_category,
            "confidence": round(scores[top_category], 4),
            "all_scores": {k: round(v, 4) for k, v in scores.items()},
        }

    def evaluate(self, texts: list[str], labels: list[str]) -> str:
        """
        Evaluate on a labelled test set. Returns a full classification
        report (precision, recall, F1 per class) as a string.
        """
        cleaned = [preprocess_text(t) for t in texts]
        predictions = self.pipeline.predict(cleaned)
        return classification_report(labels, predictions)

    def save(self, path: Optional[str] = None) -> None:
        """Persist the trained pipeline to disk using joblib."""
        save_path = Path(path or settings.classifier_model_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(
            {"pipeline": self.pipeline, "categories": self.categories},
            save_path,
        )
        logger.info(f"Classifier saved to {save_path}")

    @classmethod
    def load(cls, path: Optional[str] = None) -> "DocumentClassifier":
        """Load a previously saved classifier from disk."""
        load_path = Path(path or settings.classifier_model_path)
        if not load_path.exists():
            raise FileNotFoundError(
                f"No saved model at {load_path}. Run the training notebook first."
            )
        data = joblib.load(load_path)
        instance = cls()
        instance.pipeline = data["pipeline"]
        instance.categories = data["categories"]
        instance.is_trained = True
        logger.info(f"Classifier loaded from {load_path}")
        return instance
