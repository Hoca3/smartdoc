"""
ml/llm_analyzer.py
──────────────────
LLM-powered document analysis using Claude (or OpenAI as fallback).

PROMPT ENGINEERING CONCEPTS demonstrated here:
  1. System prompt  — sets the model's role and output format constraints
  2. Few-shot examples — showing the model exactly what output you want
  3. Chain-of-thought — asking the model to reason before concluding
  4. Structured output — asking for JSON so we can parse results reliably
  5. Temperature control — low temp for deterministic structured tasks

WHY structure the output as JSON?
  We need to display results in a UI, not just show the raw LLM text.
  By asking for JSON, we can map fields to UI components reliably.
  The system prompt and the JSON schema together form a "contract" with the LLM.

FALLBACK strategy:
  If the LLM API is unavailable or the key is missing, the analyzer
  degrades gracefully — it returns a minimal response with a warning
  instead of crashing the whole API.
"""

import json
import logging
import re
from typing import Optional

from config.settings import settings

logger = logging.getLogger(__name__)

# ── Prompt Templates ──────────────────────────────────────────────────────────

SYSTEM_PROMPT = """You are an expert document analyst. When given a document, you extract:
- A concise summary (2-3 sentences)
- The top 5 key topics / themes
- The writing style and tone
- Actionable insights or notable characteristics
- Any red flags or missing elements

IMPORTANT: You MUST respond with valid JSON only. No markdown, no explanation outside the JSON.
Use exactly this structure:
{
  "summary": "...",
  "key_topics": ["topic1", "topic2", "topic3", "topic4", "topic5"],
  "tone": "...",
  "insights": ["insight1", "insight2", "insight3"],
  "flags": ["flag1"],
  "word_count_estimate": 250,
  "readability": "professional"
}
"""

# Few-shot example to show the model exactly what we want
FEW_SHOT_EXAMPLE_USER = """Document:
John Smith | john.smith@email.com | LinkedIn: linkedin.com/in/johnsmith
Software Engineer with 3 years experience in Python and React.
Education: BSc Computer Science, TU Berlin, 2021.
Work Experience:
- Junior Developer, StartupXYZ (2021-2023): Built REST APIs with FastAPI.
Skills: Python, JavaScript, Docker, PostgreSQL"""

FEW_SHOT_EXAMPLE_ASSISTANT = """{
  "summary": "A software engineer resume with 3 years of experience, focusing on Python backend development and React frontend work, based in the Berlin area.",
  "key_topics": ["Python development", "REST APIs", "FastAPI", "React", "Computer Science education"],
  "tone": "professional and concise",
  "insights": [
    "Good technical skill breadth covering both frontend and backend",
    "FastAPI experience is highly relevant for modern Python roles",
    "LinkedIn profile indicates active professional presence"
  ],
  "flags": [
    "No GitHub or portfolio link included",
    "Gap between education (2021) and first job not explained"
  ],
  "word_count_estimate": 85,
  "readability": "professional"
}"""


def _call_anthropic(text: str, max_chars: int = 3000) -> dict:
    """
    Call the Anthropic Claude API and parse the JSON response.

    We truncate very long documents to avoid hitting context limits.
    In production you'd use chunking + map-reduce summarisation instead.
    """
    import anthropic

    client = anthropic.Anthropic(api_key=settings.anthropic_api_key)

    truncated = text[:max_chars] + ("..." if len(text) > max_chars else "")

    response = client.messages.create(
        model="claude-opus-4-5",
        max_tokens=settings.max_tokens,
        temperature=0.2,          # Low temperature = more deterministic JSON output
        system=SYSTEM_PROMPT,
        messages=[
            # Few-shot example: we show a worked example first
            {"role": "user", "content": FEW_SHOT_EXAMPLE_USER},
            {"role": "assistant", "content": FEW_SHOT_EXAMPLE_ASSISTANT},
            # Actual document to analyse
            {"role": "user", "content": f"Document:\n{truncated}"},
        ],
    )

    raw_text = response.content[0].text

    # Strip markdown code fences if the model added them despite instructions
    cleaned = re.sub(r"```(?:json)?|```", "", raw_text).strip()
    return json.loads(cleaned)


def _call_openai(text: str, max_chars: int = 3000) -> dict:
    """OpenAI fallback (same contract as _call_anthropic)."""
    from openai import OpenAI

    client = OpenAI(api_key=settings.openai_api_key)
    truncated = text[:max_chars] + ("..." if len(text) > max_chars else "")

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.2,
        response_format={"type": "json_object"},   # OpenAI-specific JSON mode
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": FEW_SHOT_EXAMPLE_USER},
            {"role": "assistant", "content": FEW_SHOT_EXAMPLE_ASSISTANT},
            {"role": "user", "content": f"Document:\n{truncated}"},
        ],
    )

    return json.loads(response.choices[0].message.content)


def _fallback_analysis(text: str) -> dict:
    """
    Rule-based fallback when no LLM API is configured.
    Returns a basic analysis so the rest of the pipeline still works.
    """
    words = text.split()
    return {
        "summary": f"Document with approximately {len(words)} words. LLM analysis unavailable — configure ANTHROPIC_API_KEY or OPENAI_API_KEY.",
        "key_topics": ["[LLM API not configured]"],
        "tone": "unknown",
        "insights": ["Configure an LLM API key to get deep insights"],
        "flags": ["LLM analysis is disabled"],
        "word_count_estimate": len(words),
        "readability": "unknown",
        "llm_used": "none (fallback)",
    }


def analyze_document(text: str) -> dict:
    """
    Main entry point: analyse a document using the configured LLM.

    Tries providers in priority order:
      1. Anthropic Claude (if ANTHROPIC_API_KEY is set)
      2. OpenAI (if OPENAI_API_KEY is set)
      3. Rule-based fallback (no API key required)

    Returns
    -------
    dict with keys: summary, key_topics, tone, insights, flags,
                    word_count_estimate, readability, llm_used
    """
    if settings.llm_provider == "anthropic" and settings.anthropic_api_key:
        try:
            result = _call_anthropic(text)
            result["llm_used"] = "claude-opus-4-5"
            logger.info("Document analysed with Anthropic Claude")
            return result
        except Exception as e:
            logger.warning(f"Anthropic call failed: {e}. Trying OpenAI fallback.")

    if settings.openai_api_key:
        try:
            result = _call_openai(text)
            result["llm_used"] = "gpt-4o-mini"
            logger.info("Document analysed with OpenAI")
            return result
        except Exception as e:
            logger.warning(f"OpenAI call failed: {e}. Using rule-based fallback.")

    logger.warning("No LLM API available. Using fallback analysis.")
    return _fallback_analysis(text)
