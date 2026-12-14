"""Run the full pipeline on one document and print the result.

    python -m examples.extract assets/samples/invoice.pdf
    python -m examples.extract assets/samples/receipt.pdf --doc-type receipt

Needs Ollama running locally with the models pulled (see the README); nothing leaves the
machine and no API key is involved. A one-page job takes a few minutes on a laptop.
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import argparse
import json

from ai import pipeline

# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", help="PDF or image file")
    parser.add_argument("--doc-type", help="skip classification and use this schema")
    args = parser.parse_args()

    result = pipeline.run(
        args.path,
        doc_type=args.doc_type,
        on_step=lambda step: print(f"... {step}", flush=True),
    )
    print(
        f"\n{result['doc_type']} (confidence {result['confidence']:.2f}), "
        f"needs_review={result['needs_review']}"
    )
    print(json.dumps(result["fields"], indent=2))
    if result["low_confidence_fields"]:
        print("low confidence:", ", ".join(result["low_confidence_fields"]))
    for failure in result["validation"]["failed"]:
        print(f"check failed: {failure['rule']} ({failure['detail']})")


if __name__ == "__main__":
    main()
