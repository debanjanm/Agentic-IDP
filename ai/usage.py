"""Token, latency and cost metering for LLM calls.

`ai/llm.py` records one :class:`Call` per request; anything that wants the numbers
opens a meter around the work (``with usage.meter() as calls: pipeline.run(...)``).
Meters nest and are thread-safe. With nobody metering, recording is a no-op.

Cost: OpenRouter reports the USD charged per request (``usage.cost``). A local Ollama
call has no API cost, recorded as 0.0; its price is your hardware and time.
"""

import threading
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from typing import Any

# ── Records ──────────────────────────────────────────────────────────────────


@dataclass
class Call:
    """One LLM request."""

    backend: str
    model: str
    input_tokens: int
    output_tokens: int
    seconds: float
    cost_usd: float | None


_meters: list[list[Call]] = []
_lock = threading.Lock()


# ── Metering ─────────────────────────────────────────────────────────────────


@contextmanager
def meter() -> Iterator[list[Call]]:
    """Collect every call made inside the block into the yielded list."""
    calls: list[Call] = []
    with _lock:
        _meters.append(calls)
    try:
        yield calls
    finally:
        with _lock:
            _meters.remove(calls)


def record(call: Call) -> None:
    """Add a call to every open meter."""
    with _lock:
        for calls in _meters:
            calls.append(call)


def from_openrouter(model: str, data: dict[str, Any], seconds: float) -> Call:
    """Build a Call from an OpenRouter chat-completions response body."""
    u = data.get("usage") or {}
    cost = u.get("cost")
    return Call(
        backend="openrouter",
        model=str(data.get("model") or model),
        input_tokens=int(u.get("prompt_tokens") or 0),
        output_tokens=int(u.get("completion_tokens") or 0),
        seconds=round(seconds, 3),
        cost_usd=float(cost) if isinstance(cost, int | float) else None,
    )


def from_ollama(model: str, data: dict[str, Any], seconds: float) -> Call:
    """Build a Call from an Ollama /api/chat response body (no API cost)."""
    return Call(
        backend="ollama",
        model=model,
        input_tokens=int(data.get("prompt_eval_count") or 0),
        output_tokens=int(data.get("eval_count") or 0),
        seconds=round(seconds, 3),
        cost_usd=0.0,
    )


# ── Summary ──────────────────────────────────────────────────────────────────


def summarize(calls: list[Call]) -> dict[str, Any]:
    """Totals for a list of calls; cost is None if any call's cost is unknown."""
    costs = [c.cost_usd for c in calls]
    return {
        "calls": len(calls),
        "input_tokens": sum(c.input_tokens for c in calls),
        "output_tokens": sum(c.output_tokens for c in calls),
        "llm_seconds": round(sum(c.seconds for c in calls), 2),
        "cost_usd": round(sum(c for c in costs if c is not None), 6) if all(c is not None for c in costs) else None,
        "models": sorted({c.model for c in calls}),
    }


def as_dicts(calls: list[Call]) -> list[dict[str, Any]]:
    """JSON-friendly copy of the calls."""
    return [asdict(c) for c in calls]
