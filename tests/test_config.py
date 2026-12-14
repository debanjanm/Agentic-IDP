"""Settings load from env vars; backend-specific model defaults are filled in."""

import pytest
from pydantic import ValidationError

from ai.config import Settings

_VARS = (
    "IDP_LLM_BACKEND",
    "IDP_CLASSIFY_MODEL",
    "IDP_EXTRACT_MODEL",
    "IDP_TEXT_CLASSIFY_MODEL",
    "IDP_TIMEOUT",
    "IDP_DATA_DIR",
    "OPENROUTER_API_KEY",
)


def _settings(monkeypatch, **env):
    for key in _VARS:
        monkeypatch.delenv(key, raising=False)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    return Settings(_env_file=None)


def test_ollama_defaults(monkeypatch):
    s = _settings(monkeypatch)
    assert s.idp_llm_backend == "ollama"
    assert (s.idp_classify_model, s.idp_extract_model, s.idp_text_classify_model) == (
        "qwen2.5vl:3b",
        "qwen2.5vl:3b",
        "qwen3:4b",
    )
    assert s.idp_timeout == 600.0
    assert s.openrouter_key == ""


def test_openrouter_defaults_and_casing(monkeypatch):
    s = _settings(monkeypatch, IDP_LLM_BACKEND="OpenRouter", OPENROUTER_API_KEY="sk-test")
    assert s.idp_llm_backend == "openrouter"
    assert s.idp_extract_model == "qwen/qwen3-vl-8b-instruct"
    assert s.idp_text_classify_model == "qwen/qwen3-8b"
    assert s.openrouter_key == "sk-test"
    assert "sk-test" not in repr(s)


def test_model_override_wins(monkeypatch):
    s = _settings(monkeypatch, IDP_EXTRACT_MODEL="my/model")
    assert s.idp_extract_model == "my/model"
    assert s.idp_classify_model == "qwen2.5vl:3b"


def test_unknown_backend_rejected(monkeypatch):
    with pytest.raises(ValidationError):
        _settings(monkeypatch, IDP_LLM_BACKEND="bedrock")
