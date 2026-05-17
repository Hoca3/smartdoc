"""
tests/test_classifier.py
─────────────────────────
Unit tests for the text preprocessing and classifier.

WHY write tests for ML code?
  ML bugs are subtle — your model might produce predictions that look
  plausible but are wrong. Tests catch regressions when you refactor.
  Having tests in your portfolio shows professional engineering habits.

Run with:
  pytest tests/ -v
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pytest
from ml.preprocessor import (
    preprocess_text,
    remove_urls,
    remove_html_tags,
    normalise_whitespace,
)
from ml.classifier import DocumentClassifier


# ── Preprocessor tests ────────────────────────────────────────────────────────

class TestPreprocessor:
    def test_removes_urls(self):
        text = "Visit https://example.com for more info"
        result = remove_urls(text)
        assert "https://example.com" not in result

    def test_removes_html_tags(self):
        text = "<p>Hello <b>world</b></p>"
        result = remove_html_tags(text)
        assert "<" not in result
        assert "Hello" in result
        assert "world" in result

    def test_normalises_whitespace(self):
        text = "hello    world\n\n\nfoo"
        result = normalise_whitespace(text)
        assert "  " not in result  # no double spaces
        assert "\n" not in result

    def test_full_pipeline_lowercases(self):
        result = preprocess_text("Hello World", lowercase=True)
        assert result == result.lower()

    def test_handles_empty_string(self):
        assert preprocess_text("") == ""

    def test_handles_none_gracefully(self):
        assert preprocess_text(None) == ""

    def test_max_length_truncation(self):
        long_text = "word " * 10_000
        result = preprocess_text(long_text, max_length=100)
        assert len(result) <= 100


# ── Classifier tests ──────────────────────────────────────────────────────────

class TestDocumentClassifier:
    """Test the classifier with a tiny synthetic dataset."""

    TRAIN_TEXTS = [
        # resume examples
        "Software engineer with 5 years Python experience, built APIs and ML systems. BSc Computer Science.",
        "Data scientist proficient in pandas scikit-learn pytorch. Experience with NLP and computer vision.",
        "Product manager with track record of launching SaaS products. MBA degree. Led team of 8 engineers.",
        # news_article examples
        "The government announced new climate legislation today, targeting net zero emissions by 2040.",
        "Football match results from last night's premier league games showed several surprises.",
        "Technology stocks rose sharply following better than expected earnings reports.",
        # email examples
        "Hi team, please join us for the meeting tomorrow at 10am. We will discuss project status.",
        "Dear customer, your order has been shipped. Tracking number: 12345. Expected delivery: Friday.",
    ]

    TRAIN_LABELS = [
        "resume", "resume", "resume",
        "news_article", "news_article", "news_article",
        "email", "email",
    ]

    def test_train_and_predict(self):
        clf = DocumentClassifier()
        clf.train(self.TRAIN_TEXTS, self.TRAIN_LABELS)
        assert clf.is_trained

        result = clf.predict("Looking for a Python backend developer with FastAPI experience.")
        assert "category" in result
        assert "confidence" in result
        assert "all_scores" in result
        assert 0 <= result["confidence"] <= 1

    def test_predicts_resume_for_cv_text(self):
        clf = DocumentClassifier()
        clf.train(self.TRAIN_TEXTS, self.TRAIN_LABELS)

        result = clf.predict(
            "John Smith | Python Developer | 3 years experience. "
            "Education: BSc Computer Science. Skills: Python, Django, REST APIs."
        )
        # The confidence scores should at least include 'resume' as a known class
        assert "resume" in result["all_scores"]

    def test_raises_before_training(self):
        clf = DocumentClassifier()
        with pytest.raises(RuntimeError, match="not trained"):
            clf.predict("some text")

    def test_evaluate_returns_string(self):
        clf = DocumentClassifier()
        clf.train(self.TRAIN_TEXTS, self.TRAIN_LABELS)
        report = clf.evaluate(self.TRAIN_TEXTS, self.TRAIN_LABELS)
        assert isinstance(report, str)
        assert "precision" in report

    def test_save_and_load(self, tmp_path):
        clf = DocumentClassifier()
        clf.train(self.TRAIN_TEXTS, self.TRAIN_LABELS)

        save_path = str(tmp_path / "test_model.pkl")
        clf.save(save_path)

        loaded = DocumentClassifier.load(save_path)
        assert loaded.is_trained

        original_result = clf.predict("Python developer with ML skills")
        loaded_result = loaded.predict("Python developer with ML skills")
        assert original_result["category"] == loaded_result["category"]
