"""Check a labelled sample against its page text. No LLM, no API key.

    python -m examples.check_sample assets/samples/invoice.pdf
    python -m examples.check_sample assets/samples/invoice.pdf --set tax_amount=200.55
    python -m examples.check_sample assets/samples/invoice.pdf --set tax_amount=20 --set total_amount=1300

`--set name=value` adds or overrides a field (value parsed as JSON), so you can see a rule
run, or fail. A count such as the receipt's `items` is never printed on the page, so
"NOT on page" is expected for it.

Each field in the sibling label file (`invoice.json` next to `invoice.pdf`) is looked up
on the page with the same grounding check the pipeline uses to cap confidence. Then the
document type's own `x-checks` rules run over the label. This is the part of the pipeline
that needs no model, so it shows what the verifier's output is held against.
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import argparse
import json
from pathlib import Path

from ai import doc, ground, registry, validate

# ── Helpers ───────────────────────────────────────────────────────────────────

GROUNDED_LABEL = {True: "on page", False: "NOT on page", None: "can't tell"}


def load_label(pdf: Path) -> dict:
    """Read the label file that sits next to `pdf` (same name, `.json`)."""
    return json.loads(pdf.with_suffix(".json").read_text())


def parse_override(text: str) -> tuple[str, object]:
    """Split `name=value`; the value is JSON when it parses, else a plain string."""
    name, _, raw = text.partition("=")
    try:
        return name, json.loads(raw)
    except json.JSONDecodeError:
        return name, raw


# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pdf", type=Path)
    parser.add_argument("--doc-type", help="schema to validate against (default: file name)")
    parser.add_argument("--set", action="append", default=[], metavar="NAME=VALUE")
    args = parser.parse_args()

    label = load_label(args.pdf)
    label.update(parse_override(item) for item in args.set)
    text = "\n".join(page.text for page in doc.load_pages(args.pdf))

    print("Grounding (is each labelled value on the page?)")
    for name, value in label.items():
        print(f"  {name:<18} {value!r:<28} {GROUNDED_LABEL[ground.grounded(value, text)]}")

    schema = registry.load(args.doc_type or args.pdf.stem)
    result = validate.check(schema, label)
    print(f"\nCross-field checks: {result['ran']} ran, {result['skipped']} skipped")
    for failure in result["failed"]:
        print(f"  FAILED {failure['rule']}: {failure['detail']}")


if __name__ == "__main__":
    main()
