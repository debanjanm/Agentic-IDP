"""Usage metering, confidence calibration and model comparison. No model, no network."""

import json
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "evals")]

import calibration  # noqa: E402
import compare_models as cm  # noqa: E402

from ai import llm, usage  # noqa: E402


class _Resp:
    def __init__(self, payload):
        self._payload, self.status_code = payload, 200

    def json(self):
        return self._payload

    def raise_for_status(self):
        pass


# ── usage ────────────────────────────────────────────────────────────────────


def test_meter_collects_openrouter_and_ollama_calls(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    payload = {
        "model": "qwen/x",
        "choices": [{"message": {"content": "{}"}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "cost": 0.0004},
    }
    monkeypatch.setattr(httpx, "post", lambda *a, **k: _Resp(payload))
    with usage.meter() as outer:
        llm._post_openrouter({"model": "qwen/x"})
        with usage.meter() as inner:
            monkeypatch.setattr(
                httpx,
                "post",
                lambda *a, **k: _Resp({"message": {"content": "{}"}, "prompt_eval_count": 50, "eval_count": 5}),
            )
            llm._post({"model": "qwen2.5vl:3b"})
    assert len(outer) == 2 and len(inner) == 1
    assert (outer[0].backend, outer[0].input_tokens, outer[0].cost_usd) == ("openrouter", 100, 0.0004)
    assert (inner[0].backend, inner[0].output_tokens, inner[0].cost_usd) == ("ollama", 5, 0.0)
    s = usage.summarize(outer)
    assert s["calls"] == 2 and s["input_tokens"] == 150 and s["cost_usd"] == 0.0004
    llm._post({"model": "m"})  # no meter open: recording is a no-op
    assert len(outer) == 2


def test_unknown_cost_makes_total_unknown():
    calls = [usage.Call("openrouter", "m", 1, 1, 0.1, None), usage.Call("ollama", "m", 1, 1, 0.1, 0.0)]
    assert usage.summarize(calls)["cost_usd"] is None


def test_openrouter_body_asks_for_usage():
    assert llm._openrouter_body("hi", None, None, "m", None)["usage"] == {"include": True}


# ── calibration ──────────────────────────────────────────────────────────────


def _row(conf_by_field, right_by_field):
    return {"rows": {f: (ok, ok) for f, ok in right_by_field.items()}, "confidence": conf_by_field}


RESULTS = [
    _row({"total": [0.95, 0.95], "date": [0.9, 0.4]}, {"total": True, "date": False}),
    _row({"total": [0.9, 0.9], "date": [0.95, 0.95]}, {"total": True, "date": True}),
    _row({"total": [0.9, 0.4]}, {"total": False}),
    {"error": "boom"},
]


def test_pairs_use_raw_or_capped_confidence():
    assert calibration.pairs(RESULTS, "raw") == [(0.95, True), (0.9, False), (0.9, True), (0.95, True), (0.9, False)]
    assert calibration.pairs(RESULTS, "capped")[1] == (0.4, False)


def test_capping_improves_calibration_on_overconfident_wrong_fields():
    rep = calibration.report(RESULTS)
    assert rep["capped"]["ece"] < rep["raw"]["ece"]
    at = rep["capped"]["at_0.6"]
    assert at["errors_caught"] == 1.0 and at["accepted_error_rate"] == 0.0 and at["review_rate"] == 0.4
    assert rep["raw"]["at_0.6"]["errors_caught"] == 0.0


def test_reliability_ece_brier_basics():
    data = [(1.0, True), (1.0, True), (0.0, False)]
    assert calibration.ece(data) == 0.0 and calibration.brier(data) == 0.0
    bins = calibration.reliability([(0.25, True), (0.35, False)], bins=4)
    assert bins[1]["n"] == 2 and bins[1]["accuracy"] == 0.5
    assert calibration.ece([]) is None


def test_calibration_markdown_and_plots(tmp_path):
    pytest.importorskip("matplotlib")
    rep = calibration.report(RESULTS)
    md = calibration.to_markdown(rep)
    assert "capped on evidence" in md and md.count("\n") == 4
    paths = calibration.plot(rep, tmp_path)
    assert [p.name for p in paths] == ["reliability.png", "threshold.png"] and all(p.stat().st_size for p in paths)


# ── model comparison ─────────────────────────────────────────────────────────


def test_parse_config_and_env():
    cfg = cm.parse_config("local=ollama,qwen2.5vl:3b,qwen3:4b")
    assert cfg == {"name": "local", "backend": "ollama", "vision": "qwen2.5vl:3b", "text": "qwen3:4b"}
    env = cm.config_env(cm.parse_config("or=openrouter,qwen/qwen3-vl-8b-instruct"))
    assert env["IDP_LLM_BACKEND"] == "openrouter" and env["IDP_EXTRACT_MODEL"] == "qwen/qwen3-vl-8b-instruct"
    assert env["IDP_TEXT_CLASSIFY_MODEL"] == ""
    with pytest.raises(ValueError):
        cm.parse_config("bad=azure,x")


def _doc(right, flagged, seconds, cost, conf=0.9):
    return {
        "rows": {"total": (right, right)},
        "confidence": {"total": [conf, conf]},
        "signals": {},
        "flagged": flagged,
        "rules_failed": False,
        "type_ok": None,
        "seconds": seconds,
        "usage": {"input_tokens": 900, "output_tokens": 100, "cost_usd": cost},
    }


def test_score_setup_and_report(tmp_path):
    results = [
        _doc(True, False, 10, 0.001),
        _doc(False, True, 30, 0.003, conf=0.4),
        {"error": "x", "seconds": 5, "usage": {"cost_usd": 0.0}},
    ]
    s = cm.score_setup(results)
    assert s["field_accuracy"] == 0.5 and s["docs_all_right"] == 0.5 and s["wrong_docs_flagged"] == 1.0
    assert s["p50_seconds"] == 10 and s["p95_seconds"] == 30 and s["cost_per_doc_usd"] == round(0.004 / 3, 6)
    s_unknown = cm.score_setup([_doc(True, False, 1, None)])
    assert s_unknown["cost_per_doc_usd"] is None
    summary = {
        "date": "2026-12-15",
        "doc_type": "invoice",
        "documents": "3 documents",
        "setups": {"local": {"config": cm.parse_config("local=ollama,qwen2.5vl:3b"), "scores": s}},
    }
    md = cm.to_markdown(summary)
    assert "| local (ollama) | `qwen2.5vl:3b` | 50% |" in md and "$1.33" in md
    json.dumps(summary)
    if pytest.importorskip("matplotlib"):
        assert cm.plot(summary, tmp_path).exists()


def test_eval_score_case_keeps_raw_and_capped_confidence():
    import eval as ev

    from ai import registry

    schema = registry.load("receipt")
    result = {
        "schema": schema,
        "fields": {"total_amount": 9.0},
        "needs_review": False,
        "validation": {"failed": []},
        "trace": [{"step": "extract", "fields": {"total_amount": 9.0}}],
        "doc_type": "receipt",
        "field_confidence": {"total_amount": 0.4},
        "raw_field_confidence": {"total_amount": 0.95},
    }
    row = ev.score_case({"total_amount": "9.00", "merchant_name": "x"}, result)
    assert row["confidence"] == {"total_amount": [0.95, 0.4]}
