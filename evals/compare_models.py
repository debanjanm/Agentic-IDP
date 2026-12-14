"""Compare model setups on the same documents: accuracy, calibration, latency and cost.

    python evals/compare_models.py assets/eval/invoices --doc-type invoice --known-type -n 20
    python evals/compare_models.py assets/eval/receipts --doc-type receipt --known-type \\
        --config "local=ollama,qwen2.5vl:3b,qwen3:4b" \\
        --config "or-qwen8b=openrouter,qwen/qwen3-vl-8b-instruct,qwen/qwen3-8b"

Each --config is NAME=BACKEND,VISION_MODEL[,TEXT_MODEL]; the vision model does extraction
and verification (and image classification), the text model text-only classification.
Without --config it compares the two built-in defaults: local Ollama qwen and OpenRouter qwen.

Every setup runs `evals/eval.py` in its own process (model choice is read from the
environment at import), so results are exactly what that script reports. Then per setup:
field accuracy after verify, documents fully right, share of wrong documents flagged for
review, share of right documents flagged anyway, ECE of the capped confidence, p50/p95
seconds per document, tokens and USD cost per document (OpenRouter's billed cost; local
Ollama is $0 API cost, paid in hardware and time instead).

Output: artifacts/compare-<time>/ with one result file per setup, summary.json,
summary.md and, with matplotlib, accuracy_vs_cost.png. --reuse skips setups whose
result file already exists in --out.
"""

import argparse
import json
import math
import os
import subprocess  # nosec B404 - runs our own eval.py with sys.executable
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(HERE)]

import calibration  # noqa: E402
import eval as ev  # noqa: E402

# ── Setups ───────────────────────────────────────────────────────────────────

DEFAULT_CONFIGS = [
    "ollama-qwen2.5vl-3b=ollama,qwen2.5vl:3b,qwen3:4b",
    "openrouter-qwen3-vl-8b=openrouter,qwen/qwen3-vl-8b-instruct,qwen/qwen3-8b",
]


def parse_config(spec: str) -> dict[str, str]:
    """NAME=BACKEND,VISION[,TEXT] -> {"name", "backend", "vision", "text"}."""
    name, sep, rest = spec.partition("=")
    parts = [p.strip() for p in rest.split(",")]
    if not sep or not name or len(parts) < 2 or parts[0] not in ("ollama", "openrouter"):
        raise ValueError(f"bad --config {spec!r}: want NAME=ollama|openrouter,VISION_MODEL[,TEXT_MODEL]")
    return {"name": name.strip(), "backend": parts[0], "vision": parts[1], "text": parts[2] if len(parts) > 2 else ""}


def config_env(cfg: dict[str, str]) -> dict[str, str]:
    """Environment for one eval.py run: backend and model overrides."""
    env = {**os.environ, "IDP_LLM_BACKEND": cfg["backend"]}
    env["IDP_CLASSIFY_MODEL"] = env["IDP_EXTRACT_MODEL"] = cfg["vision"]
    env["IDP_TEXT_CLASSIFY_MODEL"] = cfg["text"]  # blank -> the backend's default
    return env


def run_setup(cfg: dict[str, str], eval_args: list[str], out: Path) -> None:
    """Run eval.py for one setup, writing its per-document results to `out`."""
    cmd = [sys.executable, str(HERE / "eval.py"), *eval_args, "--out", str(out)]
    print(f"\n=== {cfg['name']}: {cfg['backend']} {cfg['vision']} {cfg['text']}".rstrip(), flush=True)
    subprocess.run(cmd, env=config_env(cfg), check=True)  # nosec B603 - fixed argv, no shell


# ── Scoring ──────────────────────────────────────────────────────────────────


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(1, math.ceil(q / 100 * len(ordered))) - 1]


def _ratio(num: float, den: float) -> float | None:
    return round(num / den, 4) if den else None


def score_setup(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Accuracy, review behaviour, calibration, latency, tokens and cost for one setup."""
    s = ev.summarize(results)
    ok = [r for r in results if "error" not in r]
    n_fields = sum(n for n, _, _ in s["fields"].values())
    costs = [r.get("usage", {}).get("cost_usd") for r in results]
    known = [c for c in costs if c is not None]
    seconds = [r["seconds"] for r in results if "seconds" in r]
    tokens = sum(
        r.get("usage", {}).get("input_tokens", 0) + r.get("usage", {}).get("output_tokens", 0) for r in results
    )
    return {
        "documents": s["documents"],
        "errors": s["errors"],
        "field_accuracy": _ratio(sum(a for _, _, a in s["fields"].values()), n_fields),
        "field_accuracy_before_verify": _ratio(sum(b for _, b, _ in s["fields"].values()), n_fields),
        "docs_all_right": _ratio(s["right_docs"], len(ok)),
        "wrong_docs_flagged": _ratio(s["wrong_flagged"], s["wrong_docs"]),
        "right_docs_flagged": _ratio(s["right_flagged"], s["right_docs"]),
        "ece": calibration.ece(calibration.pairs(results, "capped")),
        "p50_seconds": _percentile(seconds, 50),
        "p95_seconds": _percentile(seconds, 95),
        "tokens_per_doc": _ratio(tokens, len(results)),
        "cost_per_doc_usd": round(sum(known) / len(known), 6) if known and len(known) == len(costs) else None,
    }


# ── Report ───────────────────────────────────────────────────────────────────

COLUMNS = [
    ("field_accuracy", "field acc.", "pct"),
    ("field_accuracy_before_verify", "before verify", "pct"),
    ("docs_all_right", "docs all right", "pct"),
    ("wrong_docs_flagged", "wrong docs flagged", "pct"),
    ("right_docs_flagged", "right docs flagged", "pct"),
    ("ece", "ECE", "num"),
    ("p50_seconds", "p50 s/doc", "sec"),
    ("p95_seconds", "p95 s/doc", "sec"),
    ("tokens_per_doc", "tokens/doc", "int"),
    ("cost_per_doc_usd", "$/1k docs", "k$"),
]


def _cell(value: Any, kind: str) -> str:
    if value is None:
        return "n/a"
    return {
        "pct": lambda v: f"{v:.0%}",
        "num": lambda v: f"{v:.3f}",
        "sec": lambda v: f"{v:.0f}",
        "int": lambda v: f"{v:,.0f}",
        "k$": lambda v: f"${v * 1000:.2f}",
    }[kind](value)


def to_markdown(summary: dict[str, Any]) -> str:
    """README-ready comparison table, one row per setup."""
    lines = [
        f"{summary['documents']} on {summary['date']}, doc type `{summary['doc_type']}`.",
        "",
        "| setup | models | " + " | ".join(label for _, label, _ in COLUMNS) + " |",
        "|---|---|" + "---|" * len(COLUMNS),
    ]
    for name, row in summary["setups"].items():
        cfg = row["config"]
        models = f"`{cfg['vision']}`" + (f" + `{cfg['text']}`" if cfg["text"] else "")
        cells = [_cell(row["scores"].get(key), kind) for key, _, kind in COLUMNS]
        lines.append(f"| {name} ({cfg['backend']}) | {models} | " + " | ".join(cells) + " |")
    lines += ["", "Local Ollama shows $0.00: no API cost; it is paid in hardware and time (see s/doc)."]
    return "\n".join(lines) + "\n"


def plot(summary: dict[str, Any], out_dir: Path) -> Path | None:
    """Accuracy vs cost per 1k documents (bubble = p50 latency); None without matplotlib."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping plot (pip install matplotlib)")
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, row in summary["setups"].items():
        s = row["scores"]
        if s["field_accuracy"] is None:
            continue
        cost = (s["cost_per_doc_usd"] or 0) * 1000
        ax.scatter(cost, s["field_accuracy"], s=40 + (s["p50_seconds"] or 0) * 2, alpha=0.6)
        ax.annotate(f"{name}\n{_cell(s['p50_seconds'], 'sec')} s/doc", (cost, s["field_accuracy"]), fontsize=7)
    ax.set(
        xlabel="USD per 1,000 documents (API)",
        ylabel="field accuracy after verify",
        ylim=(0, 1.02),
        title="Accuracy vs cost (bubble size = p50 latency)",
    )
    path = out_dir / "accuracy_vs_cost.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="compare model setups with evals/eval.py")
    ap.add_argument("folder", nargs="?", help="labelled documents, as for eval.py")
    ap.add_argument("--cord", type=int, metavar="N", help="use the first N CORD v2 test receipts")
    ap.add_argument("-n", type=int, default=20)
    ap.add_argument("--doc-type", default="receipt")
    ap.add_argument("--known-type", action="store_true")
    ap.add_argument("--config", action="append", help="NAME=BACKEND,VISION[,TEXT]; repeatable")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / time.strftime("compare-%Y%m%d-%H%M%S"))
    ap.add_argument("--reuse", action="store_true", help="skip setups whose result file already exists")
    args = ap.parse_args()
    if bool(args.folder) == bool(args.cord):
        ap.error("give either FOLDER or --cord N")
    configs = [parse_config(c) for c in (args.config or DEFAULT_CONFIGS)]
    eval_args = ([args.folder] if args.folder else ["--cord", str(args.cord)]) + [
        "-n",
        str(args.n),
        "--doc-type",
        args.doc_type,
    ]
    eval_args += ["--known-type"] if args.known_type else []
    args.out.mkdir(parents=True, exist_ok=True)

    setups = {}
    for cfg in configs:
        result_file = args.out / f"{cfg['name']}.json"
        if not (args.reuse and result_file.exists()):
            run_setup(cfg, eval_args, result_file)
        setups[cfg["name"]] = {"config": cfg, "scores": score_setup(json.loads(result_file.read_text()))}
    first = next(iter(setups.values()))["scores"]
    summary = {
        "date": time.strftime("%Y-%m-%d"),
        "doc_type": args.doc_type,
        "documents": f"{first['documents']} documents ({args.folder or 'CORD v2 test'})",
        "setups": setups,
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    (args.out / "summary.md").write_text(to_markdown(summary))
    print("\n" + to_markdown(summary))
    plot(summary, args.out)
    print(f"results: {args.out}")


if __name__ == "__main__":
    main()
