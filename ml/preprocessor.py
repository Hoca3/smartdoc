"""
ml/preprocessor.py
──────────────────
Text cleaning and normalisation before any model sees the text.

WHY does this exist as its own module?
  Garbage in, garbage out. The same preprocessing logic must run identically
  at training time AND inference time — otherwise your model is evaluated
  on different text than it was trained on (a classic bug). Centralise here.

WHAT it does:
  1. Lowercase
  2. Remove URLs, emails, HTML tags
  3. Remove excessive whitespace / newlines
  4. Optionally: remove stopwords, lemmatise (via spaCy)

WHEN to use:
  - Always call preprocess_text() before feeding text to the TF-IDF vectorizer
  - Do NOT call it before feeding text to the LLM — LLMs want natural text
"""

import re
import unicodedata
from typing import Optional


def remove_urls(text: str) -> str:
    """Strip http/https URLs and bare www. addresses."""
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"www\.\S+", " ", text)
    return text


def remove_html_tags(text: str) -> str:
    """Remove HTML/XML tags (common in scraped documents)."""
    return re.sub(r"<[^>]+>", " ", text)


def remove_emails(text: str) -> str:
    """Replace email addresses with a generic token."""
    return re.sub(r"\S+@\S+\.\S+", "EMAIL", text)


def normalise_whitespace(text: str) -> str:
    """Collapse multiple spaces/newlines into single space."""
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def remove_special_chars(text: str, keep_punctuation: bool = False) -> str:
    """
    Remove characters that are not letters, digits, or basic punctuation.
    keep_punctuation=True preserves . , ; : ! ? — useful for LLM inputs.
    """
    if keep_punctuation:
        pattern = r"[^\w\s.,;:!?'\-]"
    else:
        pattern = r"[^\w\s]"
    return re.sub(pattern, " ", text)


def normalise_unicode(text: str) -> str:
    """Convert fancy Unicode quotes, dashes, etc. to ASCII equivalents."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def preprocess_text(
    text: str,
    lowercase: bool = True,
    remove_urls_flag: bool = True,
    remove_html: bool = True,
    remove_email: bool = True,
    remove_special: bool = True,
    max_length: Optional[int] = 5000,
) -> str:
    """
    Full preprocessing pipeline for classifier input.

    Parameters
    ----------
    text         : raw document text
    lowercase    : convert to lowercase (almost always True for classifiers)
    max_length   : truncate to N chars (None = no truncation)

    Returns
    -------
    cleaned_text : ready for TF-IDF vectorisation
    """
    if not text or not isinstance(text, str):
        return ""

    text = normalise_unicode(text)

    if remove_html:
        text = remove_html_tags(text)
    if remove_urls_flag:
        text = remove_urls(text)
    if remove_email:
        text = remove_emails(text)
    if remove_special:
        text = remove_special_chars(text)
    if lowercase:
        text = text.lower()

    text = normalise_whitespace(text)

    if max_length and len(text) > max_length:
        text = text[:max_length]

    return text


def extract_text_from_pdf(pdf_bytes: bytes) -> str:
    """
    Extract plain text from a PDF file given as raw bytes.

    Requires PyMuPDF (imported as fitz). Returns concatenated text
    from all pages, separated by newlines.
    """
    try:
        import fitz  # PyMuPDF

        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        pages = [page.get_text() for page in doc]
        return "\n".join(pages)
    except ImportError:
        raise ImportError(
            "PyMuPDF not installed. Run: pip install PyMuPDF"
        )
    except Exception as e:
        raise ValueError(f"Could not extract text from PDF: {e}")
