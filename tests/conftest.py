"""Put the repo root (package `ai`) and backend/ (package `app`) on sys.path for every test.

CI runs plain `pytest tests`, which does not add the working directory to sys.path.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "backend"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
