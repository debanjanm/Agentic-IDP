"""Turn a document into pages and print each page's text. No LLM, no API key.

    python -m examples.read_pages assets/samples/invoice.pdf

A digital PDF reads from its text layer. A scan or image falls back to PaddleOCR, which
needs `paddleocr` installed (see scripts/backend.sh).
"""

# ── Imports ───────────────────────────────────────────────────────────────────
import argparse

from ai import doc

# ── CLI ───────────────────────────────────────────────────────────────────────


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", help="PDF or image file")
    parser.add_argument("--max-pages", type=int, default=10)
    args = parser.parse_args()

    for page in doc.load_pages(args.path, max_pages=args.max_pages):
        print(f"\n--- page {page.number} ({page.source}, {len(page.text)} chars) ---")
        print(page.text)


if __name__ == "__main__":
    main()
