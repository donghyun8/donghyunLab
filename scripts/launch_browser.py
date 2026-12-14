"""Entry-point script to register local datasets and launch the FiftyOne Dataset Browser."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for candidate in (str(REPO_ROOT), str(SRC_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from tools.dataset_browser.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
