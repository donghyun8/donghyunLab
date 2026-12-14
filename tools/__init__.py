"""Custom inspection, dataset browsing, augmentation, and benchmark tools."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

__all__ = [
    "augmentation_inspector",
    "benchmark",
    "dataset_browser",
    "feature_inspector",
]
