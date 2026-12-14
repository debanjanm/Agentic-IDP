# nbs (notebooks)

Explore the document pipeline in-process, without running the backend, the worker or the UI.
Notebooks only call into `ai/`; no logic lives here, so anything worth keeping moves into a package.

```bash
pip install -r nbs/requirements.txt
jupyter lab nbs/
```

| Notebook | What it does | Needs |
|----------|--------------|-------|
| `01_documents_and_schemas.ipynb` | Load a PDF into pages, preview them, browse the schema registry and `x-checks` | Nothing |
| `02_grounding_and_validation.ipynb` | Check values against the page text and run cross-field rules, on good and bad data | Nothing |
| `03_pipeline.ipynb` | Classify, extract, verify and validate with the local models; read the trace | Ollama running, models pulled |

Commit notebooks with outputs cleared, so diffs stay readable.
