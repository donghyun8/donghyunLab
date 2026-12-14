"""Environment bootstrap utilities to be invoked before importing ML frameworks."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path

from cvwb.config import WorkbenchConfig, find_repo_root, load_config

CACHE_SENSITIVE_MODULES: tuple[str, ...] = (
    "torch",
    "transformers",
    "huggingface_hub",
    "timm",
    "ultralytics",
    "fiftyone",
)

_BOOTSTRAPPED_ROOTS: set[Path] = set()


def already_imported_ml_libs() -> list[str]:
    """Return cache-sensitive ML libraries already present in sys.modules."""
    return [name for name in CACHE_SENSITIVE_MODULES if name in sys.modules]


def reset_bootstrap_state() -> None:
    """Clear recorded pre-import bootstrap roots (primarily for test isolation)."""
    _BOOTSTRAPPED_ROOTS.clear()


def is_bootstrapped(repo_root: Path | str | None = None) -> bool:
    """Return True if bootstrap() already ran cleanly for the resolved repo root."""
    try:
        root = find_repo_root(repo_root)
    except FileNotFoundError:
        return False
    return root in _BOOTSTRAPPED_ROOTS


def bootstrap(
    profile: str | None = None,
    repo_root: Path | str | None = None,
    create_dirs: bool = True,
    overwrite_env: bool = True,
    add_repo_to_sys_path: bool = True,
) -> WorkbenchConfig:
    """Configure repo-relative weight/cache env vars and return WorkbenchConfig.

    Call this at the top of scripts and notebooks before importing torch,
    transformers, timm, ultralytics, fiftyone, or tools so weight caches stay
    under model_root and runtime caches stay under cache_root.
    """
    resolved_root = find_repo_root(repo_root)
    if resolved_root not in _BOOTSTRAPPED_ROOTS:
        preloaded = already_imported_ml_libs()
        if preloaded:
            warnings.warn(
                "cvwb.env.bootstrap() was called after cache-sensitive libraries were already "
                f"imported ({', '.join(preloaded)}). Their cache directories may have already "
                "been bound at import time; call bootstrap() before importing ML libraries.",
                RuntimeWarning,
                stacklevel=2,
            )

    cfg = load_config(
        profile=profile,
        repo_root=resolved_root,
        apply_env=True,
        create_dirs=create_dirs,
        overwrite_env=overwrite_env,
    )
    if resolved_root not in _BOOTSTRAPPED_ROOTS and not already_imported_ml_libs():
        _BOOTSTRAPPED_ROOTS.add(cfg.repo_root)

    if add_repo_to_sys_path:
        root_str = str(cfg.repo_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)
    return cfg


def resolve_device(preferred: str = "auto") -> str:
    """Resolve runtime device with a warning on explicit CUDA fallback to CPU."""
    normalized = preferred.lower().strip()
    if normalized == "cpu":
        return "cpu"
    import torch

    if normalized == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if normalized == "cuda" or normalized.startswith("cuda:"):
        if torch.cuda.is_available():
            return normalized
        warnings.warn(
            f"Requested device {preferred!r} is unavailable (CUDA not active); falling back to 'cpu'.",
            RuntimeWarning,
            stacklevel=2,
        )
        return "cpu"
    return normalized
