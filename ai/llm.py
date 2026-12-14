"""LLM wrapper: Ollama (default, local) or OpenRouter (hosted).

This is the only module that knows which inference provider we use.
Pick one with IDP_LLM_BACKEND=ollama|openrouter (default ollama). OpenRouter
needs OPENROUTER_API_KEY; override its models with the same IDP_*_MODEL vars.

The key mechanism: both backends take a raw JSON Schema and constrain
decoding to it (Ollama's `format`, OpenRouter's `response_format: json_schema`),
so a schema-valid dict comes back without any output parsing. OpenRouter
requests set `require_parameters` so a provider that cannot honour the schema
is never picked silently.
"""

import json
import time

import httpx

from ai import usage
from ai.config import get_settings

# Read once at import: these are process-wide constants other modules import by name.
# An invalid IDP_LLM_BACKEND raises a pydantic ValidationError right here.
_SETTINGS = get_settings()
BACKEND = _SETTINGS.idp_llm_backend
HOST = _SETTINGS.ollama_host
OPENROUTER_URL = _SETTINGS.openrouter_base_url
CLASSIFY_MODEL = _SETTINGS.idp_classify_model
EXTRACT_MODEL = _SETTINGS.idp_extract_model
# Text-only, no vision - used when a page already has real text (native PDF
# layer or OCR), so classification skips a slow vision call entirely.
TEXT_CLASSIFY_MODEL = _SETTINGS.idp_text_classify_model
TIMEOUT = _SETTINGS.idp_timeout


class LLMError(RuntimeError):
    pass


def chat(prompt, schema=None, images=None, model=None, system=None, num_ctx=8192):
    """One turn. Returns a dict when `schema` is given, else the raw string.

    images: list of base64 PNG strings.
    """
    if BACKEND == "openrouter":
        body = _openrouter_body(prompt, schema, images, model or EXTRACT_MODEL, system)
    else:
        body = _ollama_body(prompt, schema, images, model or EXTRACT_MODEL, system, num_ctx)

    content = _post_openrouter(body) if BACKEND == "openrouter" else _post(body)
    if not schema:
        return content
    try:
        return json.loads(content)
    except json.JSONDecodeError as e:
        # Constrained decoding makes this near-impossible, but a truncated
        # response (context overflow) can still get here.
        raise LLMError(f"model returned non-JSON: {content[:300]}") from e


def _ollama_body(prompt, schema, images, model, system, num_ctx):
    msg = {"role": "user", "content": prompt}
    if images:
        msg["images"] = list(images)
    messages = ([{"role": "system", "content": system}] if system else []) + [msg]
    body = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": False,
        "options": {"temperature": 0, "num_ctx": num_ctx},
    }
    if schema:
        body["format"] = schema
    return body


def _openrouter_body(prompt, schema, images, model, system):
    parts = [{"type": "text", "text": prompt}]
    for b64 in images or []:
        parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": parts}]
    body = {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "reasoning": {"enabled": False},  # no thinking tokens: cost and latency, and we need plain JSON
        "provider": {"require_parameters": True},
        "usage": {"include": True},  # per-request token counts and USD cost, for evals
    }
    if schema:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "extraction", "strict": False, "schema": schema},
        }
    return body


def _post_openrouter(body):
    key = get_settings().openrouter_key
    if not key:
        raise LLMError("OPENROUTER_API_KEY is not set")
    last = None
    for _ in range(2):
        try:
            t0 = time.monotonic()
            r = httpx.post(f"{OPENROUTER_URL}/chat/completions", json=body, timeout=TIMEOUT,
                           headers={"Authorization": f"Bearer {key}", "X-Title": "Agentic IDP"})
            if r.status_code == 402:
                raise LLMError("OpenRouter says this account is out of credits (402)")
            if r.status_code == 401:
                raise LLMError("OpenRouter rejected the API key (401)")
            r.raise_for_status()
            data = r.json()
            if "error" in data:
                raise LLMError(f"OpenRouter error: {data['error']}")
            usage.record(usage.from_openrouter(body.get("model", ""), data, time.monotonic() - t0))
            return data["choices"][0]["message"]["content"] or ""
        except (httpx.TimeoutException, httpx.ConnectError) as e:
            last = e
        except httpx.HTTPStatusError as e:
            if e.response.status_code < 500 and e.response.status_code != 429:
                raise LLMError(f"OpenRouter HTTP {e.response.status_code}: {e.response.text[:300]}") from e
            last = e
    raise LLMError(f"OpenRouter unreachable or failing: {last}")


def _post(body):
    last = None
    for _ in range(2):  # one retry: cold model loads can blow the first timeout
        try:
            t0 = time.monotonic()
            r = httpx.post(f"{HOST}/api/chat", json=body, timeout=TIMEOUT)
            r.raise_for_status()
            data = r.json()
            usage.record(usage.from_ollama(body.get("model", ""), data, time.monotonic() - t0))
            return data["message"]["content"]
        except (httpx.TimeoutException, httpx.ConnectError) as e:
            last = e
    raise LLMError(f"Ollama unreachable or too slow at {HOST}: {last}")


def available() -> tuple[bool, str]:
    """(reachable, detail) - used by the API health check and the test skip."""
    if BACKEND == "openrouter":  # no paid call just to check health
        return (True, "ok") if get_settings().openrouter_key else (False, "OPENROUTER_API_KEY is not set")
    try:
        tags = httpx.get(f"{HOST}/api/tags", timeout=5).json()
        names = {m["name"] for m in tags.get("models", [])}
        missing = {CLASSIFY_MODEL, EXTRACT_MODEL, TEXT_CLASSIFY_MODEL} - names
        if missing:
            return False, f"missing model(s): {', '.join(sorted(missing))} - run: ollama pull {sorted(missing)[0]}"
        return True, "ok"
    except Exception as e:
        return False, f"Ollama not reachable at {HOST}: {e}"
