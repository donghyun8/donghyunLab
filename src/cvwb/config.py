"""Project configuration, repo-root relative path resolution, and hardware profiles."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

ENV_VAR_PATH_KEYS: dict[str, str] = {
    "data_root": "CVWB_DATA_ROOT",
    "model_root": "CVWB_MODEL_ROOT",
    "runs_root": "CVWB_RUNS_ROOT",
    "cache_root": "CVWB_CACHE_ROOT",
}

DEFAULT_DATA_SUBDIRS: dict[str, str] = {
    "fiftyone_zoo_datasets": "fiftyone_zoo",
}

DEFAULT_MODEL_SUBDIRS: dict[str, str] = {
    "torch": "torch",
    "huggingface": "huggingface",
    "hf_hub": "huggingface/hub",
    "timm": "timm",
    "ultralytics": "ultralytics",
    "fiftyone_zoo_models": "fiftyone",
}

DEFAULT_CACHE_SUBDIRS: dict[str, str] = {
    "ultralytics": "ultralytics",
    "fiftyone_db": "fiftyone/db",
    "matplotlib": "matplotlib",
}


@dataclass(frozen=True)
class PathsConfig:
    """Resolved absolute filesystem paths anchored to the repository root."""

    repo_root: Path
    data_root: Path
    model_root: Path
    runs_root: Path
    cache_root: Path
    torch_home: Path
    hf_home: Path
    hf_hub_cache: Path
    timm_cache_dir: Path
    ultralytics_weights_dir: Path
    yolo_config_dir: Path
    fiftyone_database_dir: Path
    fiftyone_dataset_zoo_dir: Path
    fiftyone_model_zoo_dir: Path
    matplotlib_config_dir: Path

    def cache_env_vars(self) -> dict[str, str]:
        """Return environment variable mappings for weights, datasets, and runtime caches."""
        return {
            "TORCH_HOME": str(self.torch_home),
            "HF_HOME": str(self.hf_home),
            "HF_HUB_CACHE": str(self.hf_hub_cache),
            "TIMM_CACHE_DIR": str(self.timm_cache_dir),
            "YOLO_CONFIG_DIR": str(self.yolo_config_dir),
            "FIFTYONE_DATABASE_DIR": str(self.fiftyone_database_dir),
            "FIFTYONE_DATASET_ZOO_DIR": str(self.fiftyone_dataset_zoo_dir),
            "FIFTYONE_MODEL_ZOO_DIR": str(self.fiftyone_model_zoo_dir),
            "MPLCONFIGDIR": str(self.matplotlib_config_dir),
        }

    def ensure_dirs(self, create_cache: bool = True) -> None:
        """Create configured root, weight, and cache directories if they do not exist."""
        roots = [self.data_root, self.model_root, self.runs_root, self.cache_root]
        if create_cache:
            roots.extend(
                [
                    self.torch_home,
                    self.hf_home,
                    self.hf_hub_cache,
                    self.timm_cache_dir,
                    self.ultralytics_weights_dir,
                    self.yolo_config_dir,
                    self.fiftyone_database_dir,
                    self.fiftyone_dataset_zoo_dir,
                    self.fiftyone_model_zoo_dir,
                    self.matplotlib_config_dir,
                ]
            )
        for directory in roots:
            directory.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class HardwareProfile:
    """Hardware-specific runtime defaults loaded from configs/profiles/*.yaml."""

    name: str
    description: str
    device: str
    vram_gb: int
    unified_memory: bool
    amp: bool
    amp_dtype: str
    bf16_supported: bool
    tf32: bool
    num_workers: int
    pin_memory: bool
    persistent_workers: bool
    prefetch_factor: int
    batch_sizes: dict[str, int]
    memory: dict[str, Any]
    export: dict[str, Any]
    raw: dict[str, Any] = field(default_factory=dict, repr=False)


@dataclass(frozen=True)
class WorkbenchConfig:
    """Combined paths and hardware profile configuration for the workbench."""

    repo_root: Path
    paths: PathsConfig
    profile: HardwareProfile


def _walk_up_for_marker(start: Path, require_paths_yaml: bool = False) -> Path | None:
    current = start.resolve()
    if current.is_file():
        current = current.parent
    for candidate in (current, *current.parents):
        has_pyproject = (candidate / "pyproject.toml").is_file()
        if not has_pyproject:
            continue
        if not require_paths_yaml or (candidate / "configs" / "paths.yaml").is_file():
            return candidate
    return None


def find_repo_root(start: Path | str | None = None) -> Path:
    """Locate the repository root via explicit start path, CVWB_ROOT, module path, or CWD."""
    if start is not None:
        found = _walk_up_for_marker(Path(start))
        if found is not None:
            return found
        raise FileNotFoundError(f"Could not find pyproject.toml above {start!r}")

    env_root = os.environ.get("CVWB_ROOT", "").strip()
    if env_root:
        candidate = Path(env_root).expanduser().resolve()
        if candidate.is_dir():
            return candidate
        raise FileNotFoundError(f"CVWB_ROOT does not point to an existing directory: {candidate}")

    module_match = _walk_up_for_marker(Path(__file__).resolve().parent, require_paths_yaml=True)
    if module_match is not None:
        return module_match

    cwd_match = _walk_up_for_marker(Path.cwd(), require_paths_yaml=True)
    if cwd_match is not None:
        return cwd_match

    module_fallback = _walk_up_for_marker(Path(__file__).resolve().parent)
    if module_fallback is not None:
        return module_fallback

    raise FileNotFoundError("Could not determine repository root containing pyproject.toml")


def _resolve_relative_or_abs(value: str | Path, anchor: Path) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    return (anchor / path).resolve()


def _load_yaml_file(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return loaded


def list_profiles(repo_root: Path | str | None = None) -> list[str]:
    """Return sorted profile names available under configs/profiles."""
    root = find_repo_root(repo_root)
    profiles_dir = root / "configs" / "profiles"
    if not profiles_dir.is_dir():
        return []
    return sorted(p.stem for p in profiles_dir.glob("*.yaml"))


def load_profile(profile_name: str, repo_root: Path | str | None = None) -> HardwareProfile:
    """Load a hardware profile YAML by name from configs/profiles."""
    root = find_repo_root(repo_root)
    profile_path = root / "configs" / "profiles" / f"{profile_name}.yaml"
    if not profile_path.is_file():
        available = ", ".join(list_profiles(root))
        raise FileNotFoundError(
            f"Unknown hardware profile {profile_name!r} at {profile_path}. "
            f"Available profiles: {available}"
        )

    data = _load_yaml_file(profile_path)
    precision = data.get("precision", {})
    dataloader = data.get("dataloader", {})

    return HardwareProfile(
        name=str(data.get("name", profile_name)),
        description=str(data.get("description", "")),
        device=str(data.get("device", "cpu")),
        vram_gb=int(data.get("vram_gb", 0)),
        unified_memory=bool(data.get("unified_memory", False)),
        amp=bool(precision.get("amp", False)),
        amp_dtype=str(precision.get("amp_dtype", "float32")),
        bf16_supported=bool(precision.get("bf16_supported", False)),
        tf32=bool(precision.get("tf32", False)),
        num_workers=int(dataloader.get("num_workers", 2)),
        pin_memory=bool(dataloader.get("pin_memory", False)),
        persistent_workers=bool(dataloader.get("persistent_workers", False)),
        prefetch_factor=int(dataloader.get("prefetch_factor", 2)),
        batch_sizes={str(k): int(v) for k, v in data.get("batch_sizes", {}).items()},
        memory=dict(data.get("memory", {})),
        export=dict(data.get("export", {})),
        raw=data,
    )


def apply_cache_env(paths: PathsConfig, overwrite: bool = True) -> dict[str, str]:
    """Export ML library weight and cache environment variables from resolved PathsConfig."""
    applied: dict[str, str] = {}
    for key, value in paths.cache_env_vars().items():
        if overwrite or key not in os.environ:
            os.environ[key] = value
        applied[key] = os.environ[key]
    return applied


def load_config(
    profile: str | None = None,
    repo_root: Path | str | None = None,
    apply_env: bool = True,
    create_dirs: bool = False,
    overwrite_env: bool = True,
) -> WorkbenchConfig:
    """Load merged path settings and hardware profile anchored to repo_root."""
    root = find_repo_root(repo_root)
    base_cfg_path = root / "configs" / "paths.yaml"
    if not base_cfg_path.is_file():
        raise FileNotFoundError(f"Missing base paths config: {base_cfg_path}")

    base_cfg = _load_yaml_file(base_cfg_path)
    local_cfg_path = root / "configs" / "paths.local.yaml"
    local_cfg = _load_yaml_file(local_cfg_path) if local_cfg_path.is_file() else {}

    merged_paths: dict[str, str] = {
        "data_root": "./datasets",
        "model_root": "./model_zoo/weights",
        "runs_root": "./runs",
        "cache_root": "./runs/cache",
    }
    merged_paths.update(base_cfg.get("paths", {}))
    merged_paths.update(local_cfg.get("paths", {}))

    for field_name, env_key in ENV_VAR_PATH_KEYS.items():
        override = os.environ.get(env_key, "").strip()
        if override:
            merged_paths[field_name] = override

    data_root = _resolve_relative_or_abs(merged_paths["data_root"], root)
    model_root = _resolve_relative_or_abs(merged_paths["model_root"], root)
    runs_root = _resolve_relative_or_abs(merged_paths["runs_root"], root)
    cache_root = _resolve_relative_or_abs(merged_paths["cache_root"], root)

    data_subdirs = dict(DEFAULT_DATA_SUBDIRS)
    data_subdirs.update(base_cfg.get("data_subdirs", {}))
    data_subdirs.update(local_cfg.get("data_subdirs", {}))

    model_subdirs = dict(DEFAULT_MODEL_SUBDIRS)
    model_subdirs.update(base_cfg.get("model_subdirs", {}))
    model_subdirs.update(local_cfg.get("model_subdirs", {}))

    cache_subdirs = dict(DEFAULT_CACHE_SUBDIRS)
    cache_subdirs.update(base_cfg.get("cache_subdirs", {}))
    cache_subdirs.update(local_cfg.get("cache_subdirs", {}))

    paths = PathsConfig(
        repo_root=root,
        data_root=data_root,
        model_root=model_root,
        runs_root=runs_root,
        cache_root=cache_root,
        torch_home=_resolve_relative_or_abs(model_subdirs["torch"], model_root),
        hf_home=_resolve_relative_or_abs(model_subdirs["huggingface"], model_root),
        hf_hub_cache=_resolve_relative_or_abs(model_subdirs["hf_hub"], model_root),
        timm_cache_dir=_resolve_relative_or_abs(model_subdirs["timm"], model_root),
        ultralytics_weights_dir=_resolve_relative_or_abs(model_subdirs["ultralytics"], model_root),
        yolo_config_dir=_resolve_relative_or_abs(cache_subdirs["ultralytics"], cache_root),
        fiftyone_database_dir=_resolve_relative_or_abs(cache_subdirs["fiftyone_db"], cache_root),
        fiftyone_dataset_zoo_dir=_resolve_relative_or_abs(
            data_subdirs["fiftyone_zoo_datasets"], data_root
        ),
        fiftyone_model_zoo_dir=_resolve_relative_or_abs(
            model_subdirs["fiftyone_zoo_models"], model_root
        ),
        matplotlib_config_dir=_resolve_relative_or_abs(cache_subdirs["matplotlib"], cache_root),
    )

    selected_profile = (
        profile
        or os.environ.get("CVWB_PROFILE", "").strip()
        or str(local_cfg.get("default_profile", "")).strip()
        or str(base_cfg.get("default_profile", "")).strip()
        or "cpu"
    )
    hw_profile = load_profile(selected_profile, repo_root=root)

    if create_dirs:
        paths.ensure_dirs(create_cache=True)
    if apply_env:
        apply_cache_env(paths, overwrite=overwrite_env)

    return WorkbenchConfig(repo_root=root, paths=paths, profile=hw_profile)
