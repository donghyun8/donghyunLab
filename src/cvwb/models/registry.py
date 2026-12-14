"""Pretrained model registry loading and schema validation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from cvwb.config import find_repo_root

VALID_TASKS: frozenset[str] = frozenset({"classification", "detection"})
VALID_LIBRARIES: frozenset[str] = frozenset({"torchvision", "timm", "ultralytics", "huggingface"})
VALID_COLOR_FORMATS: frozenset[str] = frozenset({"RGB", "BGR"})
VALID_OUTPUT_SCHEMAS: frozenset[str] = frozenset({"ClassificationOutput", "DetectionOutput"})

TASK_TO_OUTPUT_SCHEMA: dict[str, str] = {
    "classification": "ClassificationOutput",
    "detection": "DetectionOutput",
}

REQUIRED_MODEL_FIELDS: frozenset[str] = frozenset(
    {
        "name",
        "task",
        "library",
        "model_id",
        "weights",
        "input_size",
        "mean",
        "std",
        "color_format",
        "num_classes",
        "output_schema",
        "estimated_vram_mb",
        "fp16_verified",
        "cache_subdir",
        "reference",
    }
)


@dataclass(frozen=True)
class ModelSpec:
    """Validated metadata specification for one registered pretrained model."""

    name: str
    task: str
    library: str
    model_id: str
    weights: str
    input_size: tuple[int, int] | None
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    color_format: str
    num_classes: int
    output_schema: str
    estimated_vram_mb: int
    fp16_verified: bool
    cache_subdir: str
    reference: str
    crop_pct: float = 0.875
    lightweight: bool = False
    fp16_notes: str = ""
    description: str = ""
    aliases: tuple[str, ...] = ()

    def weight_dir(self, model_root: Path | str) -> Path:
        """Return resolved backend weight cache directory under model_root."""
        return (Path(model_root).expanduser() / self.cache_subdir).resolve()

    def ultralytics_weight_path(self, model_root: Path | str) -> Path:
        """Return explicit absolute weight file path for Ultralytics checkpoints."""
        return (self.weight_dir(model_root) / self.weights).resolve()


@dataclass(frozen=True)
class ModelRegistry:
    """Validated collection of all registered pretrained models."""

    schema_version: str
    registry_path: Path
    models: dict[str, ModelSpec]

    def alias_map(self) -> dict[str, str]:
        """Return mapping from model aliases to canonical model names."""
        mapping: dict[str, str] = {}
        for canonical, spec in self.models.items():
            for alias in spec.aliases:
                mapping[alias] = canonical
        return mapping

    def resolve_name(self, name: str) -> str:
        """Resolve a canonical model name or alias."""
        if name in self.models:
            return name
        aliases = self.alias_map()
        if name in aliases:
            return aliases[name]
        available = ", ".join(self.models.keys())
        raise KeyError(f"Unknown model {name!r}. Available models: {available}")

    def get(self, name: str) -> ModelSpec:
        """Return ModelSpec by canonical name or alias."""
        return self.models[self.resolve_name(name)]

    def list_specs(
        self,
        *,
        task: str | None = None,
        library: str | None = None,
    ) -> list[ModelSpec]:
        """Return registered ModelSpec objects filtered by optional task and library."""
        if task is not None and task not in VALID_TASKS:
            raise ValueError(f"Invalid task filter {task!r}. Expected one of {sorted(VALID_TASKS)}")
        if library is not None and library not in VALID_LIBRARIES:
            raise ValueError(
                f"Invalid library filter {library!r}. Expected one of {sorted(VALID_LIBRARIES)}"
            )
        result: list[ModelSpec] = []
        for spec in self.models.values():
            if task is not None and spec.task != task:
                continue
            if library is not None and spec.library != library:
                continue
            result.append(spec)
        return result

    def list_names(
        self,
        *,
        task: str | None = None,
        library: str | None = None,
    ) -> list[str]:
        """Return registered model names filtered by optional task and library."""
        return [spec.name for spec in self.list_specs(task=task, library=library)]

    def lightweight_models(self) -> list[ModelSpec]:
        """Return models marked lightweight=True for quick prefetch and smoke testing."""
        return [spec for spec in self.models.values() if spec.lightweight]


def _validate_positive_int(model_key: str, field_name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{model_key}.{field_name}: must be a positive integer, got {value!r}")
    return value


def _validate_rgb_triple(
    model_key: str,
    field_name: str,
    value: Any,
    *,
    strictly_positive: bool = False,
) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(f"{model_key}.{field_name}: must be a 3-element numeric list, got {value!r}")
    parsed: list[float] = []
    for item in value:
        if not isinstance(item, (int, float)) or isinstance(item, bool):
            raise ValueError(f"{model_key}.{field_name}: non-numeric entry {item!r}")
        fval = float(item)
        if not math.isfinite(fval):
            raise ValueError(f"{model_key}.{field_name}: non-finite entry {item!r}")
        if strictly_positive and fval <= 0.0:
            raise ValueError(f"{model_key}.{field_name}: entries must be > 0, got {item!r}")
        parsed.append(fval)
    return (parsed[0], parsed[1], parsed[2])


def _validate_input_size(model_key: str, value: Any) -> tuple[int, int] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError(f"{model_key}.input_size: must be [H, W] or null, got {value!r}")
    height = _validate_positive_int(model_key, "input_size[0]", value[0])
    width = _validate_positive_int(model_key, "input_size[1]", value[1])
    return (height, width)


def _validate_cache_subdir(model_key: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{model_key}.cache_subdir: must be a non-empty relative path string")
    subdir = value.strip()
    path = Path(subdir)
    if path.is_absolute() or path.drive or ".." in path.parts or any(":" in part for part in path.parts):
        raise ValueError(f"{model_key}.cache_subdir: unsafe path {value!r}")
    return subdir


def _validate_and_build_spec(model_key: str, raw: dict[str, Any]) -> ModelSpec:
    if not isinstance(raw, dict):
        raise ValueError(f"{model_key}: model entry must be a YAML mapping")

    missing = REQUIRED_MODEL_FIELDS - set(raw.keys())
    if missing:
        raise ValueError(f"{model_key}: missing required fields {sorted(missing)}")

    name = str(raw["name"]).strip()
    if not name or name != model_key:
        raise ValueError(f"{model_key}: field 'name' ({name!r}) must match mapping key {model_key!r}")

    task = str(raw["task"]).strip()
    if task not in VALID_TASKS:
        raise ValueError(f"{model_key}: invalid task {task!r}; expected one of {sorted(VALID_TASKS)}")

    library = str(raw["library"]).strip()
    if library not in VALID_LIBRARIES:
        raise ValueError(
            f"{model_key}: invalid library {library!r}; expected one of {sorted(VALID_LIBRARIES)}"
        )

    model_id = str(raw["model_id"]).strip()
    if not model_id:
        raise ValueError(f"{model_key}: 'model_id' must be non-empty")

    weights = str(raw["weights"]).strip()
    if not weights:
        raise ValueError(f"{model_key}: 'weights' must be non-empty")

    color_format = str(raw["color_format"]).strip()
    if color_format not in VALID_COLOR_FORMATS:
        raise ValueError(
            f"{model_key}: invalid color_format {color_format!r}; expected one of {sorted(VALID_COLOR_FORMATS)}"
        )

    output_schema = str(raw["output_schema"]).strip()
    if output_schema not in VALID_OUTPUT_SCHEMAS:
        raise ValueError(
            f"{model_key}: invalid output_schema {output_schema!r}; expected one of {sorted(VALID_OUTPUT_SCHEMAS)}"
        )
    expected_schema = TASK_TO_OUTPUT_SCHEMA[task]
    if output_schema != expected_schema:
        raise ValueError(
            f"{model_key}: output_schema {output_schema!r} does not match task {task!r} "
            f"(expected {expected_schema!r})"
        )

    fp16_verified = raw["fp16_verified"]
    if not isinstance(fp16_verified, bool):
        raise ValueError(f"{model_key}.fp16_verified: must be a boolean, got {fp16_verified!r}")

    estimated_vram_raw = raw["estimated_vram_mb"]
    if not isinstance(estimated_vram_raw, (int, float)) or isinstance(estimated_vram_raw, bool) or estimated_vram_raw <= 0:
        raise ValueError(
            f"{model_key}.estimated_vram_mb: must be a positive number, got {estimated_vram_raw!r}"
        )

    reference = str(raw["reference"]).strip()
    if not reference:
        raise ValueError(f"{model_key}: 'reference' must be non-empty")

    raw_aliases = raw.get("aliases") or ()
    if not isinstance(raw_aliases, (list, tuple)):
        raise ValueError(f"{model_key}.aliases: must be a list of strings")

    raw_crop_pct = raw.get("crop_pct", 0.875)
    if (
        not isinstance(raw_crop_pct, (int, float))
        or isinstance(raw_crop_pct, bool)
        or not math.isfinite(float(raw_crop_pct))
        or float(raw_crop_pct) <= 0.0
        or float(raw_crop_pct) > 1.0
    ):
        raise ValueError(f"{model_key}.crop_pct: must be in (0, 1], got {raw_crop_pct!r}")

    return ModelSpec(
        name=name,
        task=task,
        library=library,
        model_id=model_id,
        weights=weights,
        input_size=_validate_input_size(model_key, raw["input_size"]),
        mean=_validate_rgb_triple(model_key, "mean", raw["mean"], strictly_positive=False),
        std=_validate_rgb_triple(model_key, "std", raw["std"], strictly_positive=True),
        color_format=color_format,
        num_classes=_validate_positive_int(model_key, "num_classes", raw["num_classes"]),
        output_schema=output_schema,
        estimated_vram_mb=int(round(float(estimated_vram_raw))),
        fp16_verified=fp16_verified,
        cache_subdir=_validate_cache_subdir(model_key, raw["cache_subdir"]),
        reference=reference,
        crop_pct=float(raw_crop_pct),
        lightweight=bool(raw.get("lightweight", False)),
        fp16_notes=str(raw.get("fp16_notes", "")).strip(),
        description=str(raw.get("description", "")).strip(),
        aliases=tuple(str(a).strip() for a in raw_aliases if str(a).strip()),
    )


def load_model_registry(
    registry_path: Path | str | None = None,
    repo_root: Path | str | None = None,
) -> ModelRegistry:
    """Load and validate model_zoo/registry.yaml anchored to the repository root."""
    if registry_path is not None:
        path = Path(registry_path).expanduser().resolve()
    else:
        root = find_repo_root(repo_root)
        path = (root / "model_zoo" / "registry.yaml").resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Model registry file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Model registry must contain a YAML mapping: {path}")

    schema_version = str(data.get("schema_version", "")).strip()
    if not schema_version:
        raise ValueError(f"Model registry missing top-level 'schema_version': {path}")

    raw_models = data.get("models")
    if not isinstance(raw_models, dict) or not raw_models:
        raise ValueError(f"Model registry missing non-empty 'models' mapping: {path}")

    models: dict[str, ModelSpec] = {}
    seen_aliases: set[str] = set()
    for model_key, raw_entry in raw_models.items():
        key_str = str(model_key)
        spec = _validate_and_build_spec(key_str, raw_entry)
        for alias in spec.aliases:
            if alias in raw_models or alias in seen_aliases:
                raise ValueError(f"{key_str}: duplicate or conflicting alias {alias!r}")
            seen_aliases.add(alias)
        models[key_str] = spec

    return ModelRegistry(schema_version=schema_version, registry_path=path, models=models)


def get_model_spec(
    name: str,
    *,
    registry_path: Path | str | None = None,
    repo_root: Path | str | None = None,
) -> ModelSpec:
    """Return the validated ModelSpec for a single registered model name or alias."""
    registry = load_model_registry(registry_path=registry_path, repo_root=repo_root)
    return registry.get(name)


def list_models(
    *,
    task: str | None = None,
    library: str | None = None,
    registry_path: Path | str | None = None,
    repo_root: Path | str | None = None,
) -> list[str]:
    """Return registered model names matching optional task and library filters."""
    registry = load_model_registry(registry_path=registry_path, repo_root=repo_root)
    return registry.list_names(task=task, library=library)
