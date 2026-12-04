"""OpenRouter request shape and response handling. httpx is stubbed, no network."""

import httpx
import pytest

from ai import llm


class _Resp:
    def __init__(self, status=200, payload=None, text=""):
        self.status_code, self._payload, self.text = status, payload or {}, text

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("x", request=None, response=self)


def test_openrouter_body_has_schema_image_and_require_parameters():
    schema = {"type": "object", "properties": {"total": {"type": "number"}}}
    body = llm._openrouter_body("read it", schema, ["QUJD"], "qwen/x", "be exact")
    assert body["messages"][0] == {"role": "system", "content": "be exact"}
    parts = body["messages"][1]["content"]
    assert parts[0] == {"type": "text", "text": "read it"}
    assert parts[1]["image_url"]["url"] == "data:image/png;base64,QUJD"
    assert body["response_format"]["json_schema"]["schema"] == schema
    assert body["provider"] == {"require_parameters": True}
    assert body["temperature"] == 0


def test_openrouter_body_without_schema_has_no_response_format():
    assert "response_format" not in llm._openrouter_body("hi", None, None, "m", None)


def test_ollama_body_unchanged_shape():
    body = llm._ollama_body("hi", {"type": "object"}, ["QUJD"], "qwen2.5vl:3b", None, 4096)
    assert body["format"] == {"type": "object"} and body["options"]["num_ctx"] == 4096
    assert body["messages"][0]["images"] == ["QUJD"]


def test_post_openrouter_returns_content(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    seen = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        seen.update(url=url, auth=headers["Authorization"])
        return _Resp(payload={"choices": [{"message": {"content": '{"total": 3}'}}]})

    monkeypatch.setattr(httpx, "post", fake_post)
    assert llm._post_openrouter({"model": "m"}) == '{"total": 3}'
    assert seen["url"].endswith("/chat/completions") and seen["auth"] == "Bearer k"


def test_post_openrouter_errors(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(llm.LLMError, match="not set"):
        llm._post_openrouter({})
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Resp(status=402))
    with pytest.raises(llm.LLMError, match="credits"):
        llm._post_openrouter({})
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Resp(status=400, text="bad"))
    with pytest.raises(llm.LLMError, match="HTTP 400"):
        llm._post_openrouter({})
