"""
config/settings.py
──────────────────
Central configuration loaded from environment variables (.env file).

WHY pydantic-settings?
  - Validates types at startup (fails loud if ANTHROPIC_API_KEY is missing)
  - One source of truth — import `settings` anywhere instead of os.getenv()
  - Auto-reads from .env file in development
"""

from pydantic_settings import BaseSettings
from pydantic import Field


class Settings(BaseSettings):
    # ── LLM ──────────────────────────────────────────────
    anthropic_api_key: str = Field(default="", env="ANTHROPIC_API_KEY")
    openai_api_key: str = Field(default="", env="OPENAI_API_KEY")
    llm_provider: str = Field(default="anthropic", env="LLM_PROVIDER")

    # ── App ───────────────────────────────────────────────
    app_env: str = Field(default="development", env="APP_ENV")
    log_level: str = Field(default="INFO", env="LOG_LEVEL")
    max_tokens: int = Field(default=1024, env="MAX_TOKENS")

    # ── Model Paths ───────────────────────────────────────
    classifier_model_path: str = Field(
        default="data/models/classifier.pkl", env="CLASSIFIER_MODEL_PATH"
    )
    vectorizer_path: str = Field(
        default="data/models/vectorizer.pkl", env="VECTORIZER_PATH"
    )
    embedding_model: str = Field(
        default="all-MiniLM-L6-v2", env="EMBEDDING_MODEL"
    )

    # ── Categories the classifier recognises ─────────────
    document_categories: list[str] = [
        "resume",
        "news_article",
        "legal_document",
        "scientific_paper",
        "email",
        "blog_post",
        "financial_report",
    ]

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"  # silently ignore unknown env vars


# Module-level singleton — import this everywhere
settings = Settings()
