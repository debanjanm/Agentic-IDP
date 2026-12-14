"""Typed, env-driven settings (pydantic-settings).

Values come from real environment variables first, then the repo-root ``.env``
file, then the defaults below. ``ai/llm.py``, ``ai/ocr.py`` and the backend read
config through :func:`get_settings` instead of ``os.environ``.
"""

from pathlib import Path
from typing import Literal

from pydantic import SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# ── Paths ────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"

# Per-backend model defaults: (vision, text-only).
_MODEL_DEFAULTS = {
    "ollama": ("qwen2.5vl:3b", "qwen3:4b"),
    "openrouter": ("qwen/qwen3-vl-8b-instruct", "qwen/qwen3-8b"),
}

# ── Settings ─────────────────────────────────────────────────────────────────


class Settings(BaseSettings):
    """Application settings; field names map to upper-case env vars (``idp_timeout`` -> ``IDP_TIMEOUT``)."""

    model_config = SettingsConfigDict(env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore")

    # LLM provider
    idp_llm_backend: Literal["ollama", "openrouter"] = "ollama"
    ollama_host: str = "http://localhost:11434"
    openrouter_api_key: SecretStr | None = None
    openrouter_base_url: str = "https://openrouter.ai/api/v1"
    idp_timeout: float = 600.0

    # Models: unset means "the default for the chosen backend" (filled in by the validator below).
    idp_classify_model: str = ""
    idp_extract_model: str = ""
    idp_text_classify_model: str = ""

    # Pipeline and storage
    idp_ocr_lang: str = "en"
    idp_data_dir: Path = ROOT / "data"

    @field_validator("idp_llm_backend", mode="before")
    @classmethod
    def _normalize_backend(cls, value: object) -> object:
        """Accept any casing of the backend name (``OpenRouter`` -> ``openrouter``)."""
        return value.lower() if isinstance(value, str) else value

    @model_validator(mode="after")
    def _fill_model_defaults(self) -> "Settings":
        """Fill unset model names with the chosen backend's defaults."""
        vision, text = _MODEL_DEFAULTS[self.idp_llm_backend]
        self.idp_classify_model = self.idp_classify_model or vision
        self.idp_extract_model = self.idp_extract_model or vision
        self.idp_text_classify_model = self.idp_text_classify_model or text
        return self

    @property
    def openrouter_key(self) -> str:
        """The OpenRouter key as plain text, or ``""`` when unset."""
        return self.openrouter_api_key.get_secret_value() if self.openrouter_api_key else ""


# ── Accessor ─────────────────────────────────────────────────────────────────


def get_settings() -> Settings:
    """Load settings from the environment now.

    Not cached on purpose: the test suite changes env vars between calls, and
    parsing a handful of fields is cheap next to an LLM request.
    """
    return Settings()
