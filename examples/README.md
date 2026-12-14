# examples

Run the pipeline's building blocks from the command line, without the backend, the worker or
the Streamlit UI. Run from the repo root; the sample documents are in `assets/samples/`.

```bash
pip install pymupdf jsonschema httpx      # the three need no model
python -m examples.read_pages assets/samples/invoice.pdf     # pages + text layer
python -m examples.check_sample assets/samples/invoice.pdf   # grounding + cross-field checks
python -m examples.check_sample assets/samples/invoice.pdf --set tax_amount=20 --set total_amount=1300   # watch a rule fail
python -m examples.extract assets/samples/invoice.pdf        # full pipeline, needs Ollama
```

| Example | Needs | What it shows |
|---------|-------|---------------|
| `read_pages` | nothing extra (OCR only for scans) | How a PDF or image becomes pages with text |
| `check_sample` | nothing extra | Is each labelled value really on the page, and do the totals add up |
| `extract` | Ollama + the two models pulled | Classify, extract, verify, validate on one file; no API key, all local |

For step-by-step exploration use the notebooks in [`nbs/`](../nbs/).
