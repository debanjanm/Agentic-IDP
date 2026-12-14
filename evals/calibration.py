"""Is the field confidence calibrated? Reliability diagram, ECE and a review-threshold curve.

    python evals/calibration.py artifacts/eval-*.json [--out artifacts/calibration]

Reads per-document results written by `evals/eval.py` (each scored field carries the
verifier's own confidence and the confidence after the evidence caps, plus whether the
final value was right) and compares the two:

- **Reliability diagram**: fields bucketed by confidence; a calibrated score has bucket
  accuracy close to bucket confidence (the diagonal).
- **ECE** (expected calibration error): bucket |accuracy - confidence| weighted by bucket
  size. **Brier score**: mean squared error of confidence as a probability of being right.
- **Threshold curve**: for each review threshold t, the share of fields sent to review
  (confidence < t), the error rate among fields auto-accepted, and the share of all wrong
  fields that review catches. This is what picks the review threshold (0.6 today).

Writes calibration.json, calibration.md and, if matplotlib is installed, reliability.png
and threshold.png.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

# ── Config ───────────────────────────────────────────────────────────────────

BINS = 10
THRESHOLDS = [round(i / 20, 2) for i in range(1, 20)]  # 0.05 .. 0.95
REVIEW_THRESHOLD = 0.6  # ai.pipeline.FIELD_MIN_CONFIDENCE

Pair = tuple[float, bool]  # (confidence, final value was right)

# ── Loading ──────────────────────────────────────────────────────────────────


def pairs(results: list[dict[str, Any]], which: str = "capped") -> list[Pair]:
    """(confidence, correct) for every scored field that has a confidence.

    which: "raw" for the verifier's own claim, "capped" for the score the pipeline uses.
    """
    idx = 0 if which == "raw" else 1
    out = []
    for r in results:
        if "error" in r:
            continue
        for field, conf in r.get("confidence", {}).items():
            value = conf[idx]
            if value is not None and field in r["rows"]:
                out.append((float(value), bool(r["rows"][field][1])))
    return out


def load_results(paths: list[Path]) -> list[dict[str, Any]]:
    """Concatenate the per-document rows of several eval.py result files."""
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows += json.loads(Path(path).read_text())
    return rows


# ── Metrics ──────────────────────────────────────────────────────────────────


def reliability(data: list[Pair], bins: int = BINS) -> list[dict[str, Any]]:
    """Equal-width confidence buckets with their size, mean confidence and accuracy."""
    out = []
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        inside = [(c, ok) for c, ok in data if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        n = len(inside)
        out.append(
            {
                "lo": lo,
                "hi": hi,
                "n": n,
                "confidence": round(sum(c for c, _ in inside) / n, 4) if n else None,
                "accuracy": round(sum(ok for _, ok in inside) / n, 4) if n else None,
            }
        )
    return out


def ece(data: list[Pair], bins: int = BINS) -> float | None:
    """Expected calibration error over equal-width buckets."""
    if not data:
        return None
    total = sum(b["n"] * abs(b["accuracy"] - b["confidence"]) for b in reliability(data, bins) if b["n"])
    return round(total / len(data), 4)


def brier(data: list[Pair]) -> float | None:
    """Mean squared error of confidence as the probability the field is right."""
    return round(sum((c - ok) ** 2 for c, ok in data) / len(data), 4) if data else None


def _share(num: int, den: int) -> float | None:
    return round(num / den, 4) if den else None


def threshold_curve(data: list[Pair], thresholds: list[float] = THRESHOLDS) -> list[dict[str, Any]]:
    """Review load vs residual error for each candidate review threshold."""
    wrong_total = sum(1 for _, ok in data if not ok)
    out = []
    for t in thresholds:
        review = [(c, ok) for c, ok in data if c < t]
        accepted = [(c, ok) for c, ok in data if c >= t]
        out.append(
            {
                "threshold": t,
                "review_rate": round(len(review) / len(data), 4) if data else None,
                "accepted_error_rate": (
                    round(sum(not ok for _, ok in accepted) / len(accepted), 4) if accepted else None
                ),
                "errors_caught": round(sum(not ok for _, ok in review) / wrong_total, 4) if wrong_total else None,
            }
        )
    return out


def summarize(data: list[Pair]) -> dict[str, Any]:
    """All calibration numbers for one confidence score."""
    at = next((r for r in threshold_curve(data, [REVIEW_THRESHOLD])), {})
    return {
        "fields": len(data),
        "accuracy": round(sum(ok for _, ok in data) / len(data), 4) if data else None,
        "mean_confidence": round(sum(c for c, _ in data) / len(data), 4) if data else None,
        "ece": ece(data),
        "brier": brier(data),
        f"at_{REVIEW_THRESHOLD}": at,
        "bins": reliability(data),
        "curve": threshold_curve(data),
    }


def report(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Calibration of the raw verifier confidence and of the evidence-capped confidence."""
    return {"raw": summarize(pairs(results, "raw")), "capped": summarize(pairs(results, "capped"))}


# ── Output ───────────────────────────────────────────────────────────────────


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def to_markdown(rep: dict[str, Any]) -> str:
    """README-ready table: raw vs capped confidence."""
    lines = [
        "| confidence | fields | accuracy | mean confidence | ECE | Brier "
        f"| review rate @{REVIEW_THRESHOLD} | errors caught @{REVIEW_THRESHOLD} "
        f"| error rate of auto-accepted @{REVIEW_THRESHOLD} |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for name, label in (("raw", "verifier's own"), ("capped", "capped on evidence (used)")):
        s = rep[name]
        at = s[f"at_{REVIEW_THRESHOLD}"]
        lines.append(
            f"| {label} | {s['fields']} | {_pct(s['accuracy'])} | {_pct(s['mean_confidence'])} "
            f"| {s['ece'] if s['ece'] is not None else 'n/a'} | {s['brier'] if s['brier'] is not None else 'n/a'} "
            f"| {_pct(at.get('review_rate'))} | {_pct(at.get('errors_caught'))} "
            f"| {_pct(at.get('accepted_error_rate'))} |"
        )
    return "\n".join(lines) + "\n"


def plot(rep: dict[str, Any], out_dir: Path) -> list[Path]:
    """Reliability diagram and threshold curve as PNGs; [] if matplotlib is missing."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed: skipping plots (pip install matplotlib)")
        return []
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="perfectly calibrated")
    for name, label in (("raw", "verifier's own"), ("capped", "capped on evidence")):
        pts = [(b["confidence"], b["accuracy"]) for b in rep[name]["bins"] if b["n"]]
        if pts:
            ax.plot(*zip(*pts, strict=True), marker="o", label=f"{label} (ECE {rep[name]['ece']:.3f})")
    ax.set(xlabel="confidence", ylabel="share of fields right", xlim=(0, 1), ylim=(0, 1.02), title="Reliability")
    ax.legend(loc="lower right")
    rel = out_dir / "reliability.png"
    fig.savefig(rel, dpi=150, bbox_inches="tight")
    plt.close(fig)

    curve = rep["capped"]["curve"]
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = [c["threshold"] for c in curve]
    for key, label in (
        ("review_rate", "sent to review"),
        ("errors_caught", "wrong fields caught"),
        ("accepted_error_rate", "error rate of auto-accepted"),
    ):
        ax.plot(xs, [c[key] if c[key] is not None else float("nan") for c in curve], label=label)
    ax.axvline(REVIEW_THRESHOLD, color="grey", linestyle=":", label=f"current threshold {REVIEW_THRESHOLD}")
    ax.set(xlabel="review threshold (capped confidence)", ylabel="share", ylim=(0, 1.02), title="Review threshold")
    ax.legend(fontsize=8)
    thr = out_dir / "threshold.png"
    fig.savefig(thr, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return [rel, thr]


# ── CLI ──────────────────────────────────────────────────────────────────────


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description="calibration of field confidence from eval.py results")
    ap.add_argument("results", nargs="+", type=Path, help="eval.py result JSON file(s)")
    ap.add_argument("--out", type=Path, default=ROOT / "artifacts" / "calibration")
    args = ap.parse_args()
    rep = report(load_results(args.results))
    if not rep["capped"]["fields"]:
        sys.exit("no scored fields with a confidence (re-run evals/eval.py: older result files lack it)")
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibration.json").write_text(json.dumps(rep, indent=2))
    (args.out / "calibration.md").write_text(to_markdown(rep))
    print(to_markdown(rep))
    for path in [args.out / "calibration.json", args.out / "calibration.md", *plot(rep, args.out)]:
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
