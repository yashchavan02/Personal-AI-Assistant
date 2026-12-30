"""Central configuration loaded from environment variables and .env."""

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"

    # Public persona shown to portfolio visitors (recruiters, hiring managers, clients)
    owner_name: str = "Alex Rivera"
    owner_role: str = "Software Engineer"
    owner_contact: str = ""

    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"

    documents_dir: Path = ROOT_DIR / "documents"
    chroma_persist_dir: Path = ROOT_DIR / "storage" / "chroma_db"
    chroma_collection: str = "personal_assistant"

    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 4
    auto_ingest: bool = True

    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    cors_allow_localhost: bool = True

    # Per-IP sliding-window rate limits (in-memory, per worker process)
    rate_limit_enabled: bool = True
    rate_limit_chat_per_minute: int = Field(default=20, gt=0)
    rate_limit_ingest_per_minute: int = Field(default=5, gt=0)
    rate_limit_window_seconds: int = Field(default=60, gt=0)
    rate_limit_trust_proxy: bool = False

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]

    @property
    def cors_origin_regex(self) -> str | None:
        # Lets any localhost/127.0.0.1 dev port talk to the API without editing .env.
        # Set CORS_ALLOW_LOCALHOST=false in production if you only want explicit origins.
        if not self.cors_allow_localhost:
            return None
        return r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"

    @property
    def llm_configured(self) -> bool:
        key = (self.groq_api_key or "").strip()
        return bool(key) and not key.startswith("gsk_your_key")


settings = Settings()
