"""Official dataset registry loading and schema validation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import yaml

from cvwb.config import find_repo_root

VALID_BACKENDS: frozenset[str] = frozenset({"http", "huggingface", "fiftyone_zoo", "manual_auth"})
VALID_EXTRACT_MODES: frozenset[str] = frozenset({"tar", "zip", "manual_multipart", "none"})
VALID_PRIORITIES: frozenset[str] = frozenset({"high", "medium", "low"})
VALID_CHECKSUM_TYPES: frozenset[str | None] = frozenset({None, "md5", "sha256"})

REQUIRED_DATASET_FIELDS: frozenset[str] = frozenset(
    {
        "name",
        "version",
        "homepage",
        "tasks",
        "license",
        "license_url",
        "redistribution_allowed",
        "annotation_format",
        "storage_subdir",
        "download_backend",
        "partial_download_supported",
        "priority",
        "citation",
        "splits",
    }
)

REQUIRED_SPLIT_FIELDS: frozenset[str] = frozenset(
    {
        "size_bytes",
        "compressed_size_mib",
        "uncompressed_size_mib",
        "checksum_type",
        "checksum",
        "extract_mode",
        "extract_to",
        "strip_prefix",
        "extract_root",
        "default_download",
        "description",
    }
)


@dataclass(frozen=True)
class SplitSpec:
    """Single downloadable split belonging to a registered dataset."""

    name: str
    size_bytes: int | None
    compressed_size_mib: float
    uncompressed_size_mib: float
    checksum_type: str | None
    checksum: str | None
    extract_mode: str
    extract_to: str
    strip_prefix: str | None
    extract_root: str
    default_download: bool
    description: str
    url: str | None = None
    mirror_url: str | None = None
    filename: str | None = None
    repo_id: str | None = None
    repo_type: str | None = None
    allow_patterns: tuple[str, ...] = ()
    zoo_dataset: str | None = None
    zoo_split: str | None = None
    default_max_samples: int | None = None
    label_types: tuple[str, ...] = ()
    aliases: tuple[str, ...] = ()
    multipart_group: str | None = None

    @property
    def estimated_compressed_bytes(self) -> int:
        """Exact byte size when published, otherwise MiB estimate converted to bytes."""
        if self.size_bytes is not None:
            return self.size_bytes
        return int(self.compressed_size_mib * 1024 * 1024)

    @property
    def estimated_uncompressed_bytes(self) -> int:
        """Estimated extracted footprint in bytes."""
        return int(self.uncompressed_size_mib * 1024 * 1024)


@dataclass(frozen=True)
class DatasetSpec:
    """Authoritative metadata and split definitions for one dataset."""

    id: str
    name: str
    version: str
    homepage: str
    tasks: tuple[str, ...]
    license: str
    license_url: str
    redistribution_allowed: bool
    annotation_format: str
    storage_subdir: str
    download_backend: str
    partial_download_supported: bool
    priority: str
    citation: str
    splits: dict[str, SplitSpec]

    def dataset_dir(self, data_root: Path) -> Path:
        """Return resolved storage directory under data_root."""
        return (Path(data_root) / self.storage_subdir).resolve()

    def alias_map(self) -> dict[str, str]:
        """Return mapping from split aliases to canonical split names."""
        mapping: dict[str, str] = {}
        for split_name, spec in self.splits.items():
            for alias in spec.aliases:
                mapping[alias] = split_name
        return mapping

    def resolve_split_name(self, name: str) -> str:
        """Resolve canonical split name or alias."""
        if name in self.splits:
            return name
        aliases = self.alias_map()
        if name in aliases:
            return aliases[name]
        available = ", ".join(self.splits.keys())
        raise KeyError(
            f"Unknown split {name!r} for dataset {self.id!r}. Available splits: {available}"
        )

    def default_splits(self) -> list[SplitSpec]:
        """Return splits marked as default_download=True."""
        return [spec for spec in self.splits.values() if spec.default_download]

    def expand_splits(self, requested: Sequence[str] | None = None) -> list[SplitSpec]:
        """Resolve requested split names (including aliases and multipart siblings).

        When requested is None, returns default_download splits if defined,
        otherwise all splits for the dataset. Passing ["all"] selects every split
        unless a split is literally named "all" (which already covers the dataset).
        """
        if requested is None:
            defaults = self.default_splits()
            selected_names = [s.name for s in defaults] if defaults else list(self.splits.keys())
        else:
            selected_names = []
            for raw_name in requested:
                if raw_name == "all" and "all" not in self.splits:
                    selected_names.extend(self.splits.keys())
                else:
                    selected_names.append(self.resolve_split_name(raw_name))

        ordered: list[SplitSpec] = []
        seen: set[str] = set()
        for split_name in selected_names:
            spec = self.splits[split_name]
            if spec.multipart_group:
                for sibling in self.splits.values():
                    if sibling.multipart_group == spec.multipart_group and sibling.name not in seen:
                        ordered.append(sibling)
                        seen.add(sibling.name)
            elif split_name not in seen:
                ordered.append(spec)
                seen.add(split_name)
        return ordered


@dataclass(frozen=True)
class DatasetRegistry:
    """Validated collection of all registered datasets."""

    schema_version: str
    registry_path: Path
    datasets: dict[str, DatasetSpec]

    def get(self, dataset_id: str) -> DatasetSpec:
        """Return DatasetSpec by ID or raise KeyError with available IDs."""
        if dataset_id not in self.datasets:
            available = ", ".join(self.datasets.keys())
            raise KeyError(f"Unknown dataset {dataset_id!r}. Available datasets: {available}")
        return self.datasets[dataset_id]

    def list_ids(self) -> list[str]:
        """Return registered dataset IDs in registry order."""
        return list(self.datasets.keys())

    def priority_selections(self) -> list[tuple[DatasetSpec, list[SplitSpec]]]:
        """Return all (DatasetSpec, default_splits) pairs for default_download=True splits."""
        selections: list[tuple[DatasetSpec, list[SplitSpec]]] = []
        for spec in self.datasets.values():
            defaults = spec.default_splits()
            if defaults:
                selections.append((spec, defaults))
        return selections


def _validate_and_build_split(
    dataset_id: str,
    backend: str,
    split_name: str,
    raw: dict[str, Any],
) -> SplitSpec:
    if not isinstance(raw, dict):
        raise ValueError(f"{dataset_id}.{split_name}: split entry must be a mapping")

    missing = REQUIRED_SPLIT_FIELDS - set(raw.keys())
    if missing:
        raise ValueError(f"{dataset_id}.{split_name}: missing required fields {sorted(missing)}")

    extract_mode = str(raw["extract_mode"])
    if extract_mode not in VALID_EXTRACT_MODES:
        raise ValueError(
            f"{dataset_id}.{split_name}: invalid extract_mode {extract_mode!r}"
        )

    checksum_type = raw["checksum_type"]
    checksum = raw["checksum"]
    if checksum_type not in VALID_CHECKSUM_TYPES:
        raise ValueError(
            f"{dataset_id}.{split_name}: invalid checksum_type {checksum_type!r}"
        )
    if (checksum_type is None) != (checksum is None):
        raise ValueError(
            f"{dataset_id}.{split_name}: checksum_type and checksum must both be set or both be null"
        )

    size_bytes = raw["size_bytes"]
    if size_bytes is not None and (not isinstance(size_bytes, int) or isinstance(size_bytes, bool) or size_bytes <= 0):
        raise ValueError(f"{dataset_id}.{split_name}: size_bytes must be a positive integer or null")

    if backend == "http":
        if not raw.get("url") or not raw.get("filename"):
            raise ValueError(f"{dataset_id}.{split_name}: http backend requires 'url' and 'filename'")
        if size_bytes is None:
            raise ValueError(f"{dataset_id}.{split_name}: http backend requires exact integer 'size_bytes'")
    elif backend == "huggingface":
        if not raw.get("repo_id") or not raw.get("filename"):
            raise ValueError(
                f"{dataset_id}.{split_name}: huggingface backend requires 'repo_id' and 'filename'"
            )
        if not raw.get("allow_patterns"):
            raise ValueError(
                f"{dataset_id}.{split_name}: huggingface backend requires non-empty 'allow_patterns'"
            )
        if size_bytes is None:
            raise ValueError(
                f"{dataset_id}.{split_name}: huggingface backend requires exact integer 'size_bytes'"
            )
    elif backend == "fiftyone_zoo":
        if not raw.get("zoo_dataset") or not raw.get("zoo_split"):
            raise ValueError(
                f"{dataset_id}.{split_name}: fiftyone_zoo backend requires 'zoo_dataset' and 'zoo_split'"
            )
        if not raw.get("label_types"):
            raise ValueError(
                f"{dataset_id}.{split_name}: fiftyone_zoo backend requires non-empty 'label_types'"
            )

    raw_patterns = raw.get("allow_patterns") or ()
    raw_label_types = raw.get("label_types") or ()
    raw_aliases = raw.get("aliases") or ()

    return SplitSpec(
        name=split_name,
        size_bytes=size_bytes,
        compressed_size_mib=float(raw["compressed_size_mib"]),
        uncompressed_size_mib=float(raw["uncompressed_size_mib"]),
        checksum_type=str(checksum_type) if checksum_type is not None else None,
        checksum=str(checksum) if checksum is not None else None,
        extract_mode=extract_mode,
        extract_to=str(raw["extract_to"]),
        strip_prefix=str(raw["strip_prefix"]) if raw["strip_prefix"] is not None else None,
        extract_root=str(raw["extract_root"]),
        default_download=bool(raw["default_download"]),
        description=str(raw["description"]),
        url=str(raw["url"]) if raw.get("url") else None,
        mirror_url=str(raw["mirror_url"]) if raw.get("mirror_url") else None,
        filename=str(raw["filename"]) if raw.get("filename") else None,
        repo_id=str(raw["repo_id"]) if raw.get("repo_id") else None,
        repo_type=str(raw.get("repo_type", "dataset")) if raw.get("repo_id") else None,
        allow_patterns=tuple(str(p) for p in raw_patterns),
        zoo_dataset=str(raw["zoo_dataset"]) if raw.get("zoo_dataset") else None,
        zoo_split=str(raw["zoo_split"]) if raw.get("zoo_split") else None,
        default_max_samples=(
            int(raw["default_max_samples"]) if raw.get("default_max_samples") is not None else None
        ),
        label_types=tuple(str(t) for t in raw_label_types),
        aliases=tuple(str(a) for a in raw_aliases),
        multipart_group=str(raw["multipart_group"]) if raw.get("multipart_group") else None,
    )


def load_registry(
    registry_path: Path | str | None = None,
    repo_root: Path | str | None = None,
) -> DatasetRegistry:
    """Load and validate datasets/registry.yaml against the per-backend schema."""
    if registry_path is not None:
        path = Path(registry_path).expanduser().resolve()
    else:
        root = find_repo_root(repo_root)
        path = (root / "datasets" / "registry.yaml").resolve()

    if not path.is_file():
        raise FileNotFoundError(f"Dataset registry file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Registry file must contain a YAML mapping: {path}")

    schema_version = str(data.get("schema_version", "")).strip()
    if not schema_version:
        raise ValueError(f"Registry missing top-level 'schema_version': {path}")

    raw_datasets = data.get("datasets")
    if not isinstance(raw_datasets, dict) or not raw_datasets:
        raise ValueError(f"Registry missing non-empty 'datasets' mapping: {path}")

    datasets: dict[str, DatasetSpec] = {}
    for dataset_id, raw_ds in raw_datasets.items():
        if not isinstance(raw_ds, dict):
            raise ValueError(f"{dataset_id}: dataset entry must be a mapping")

        missing = REQUIRED_DATASET_FIELDS - set(raw_ds.keys())
        if missing:
            raise ValueError(f"{dataset_id}: missing required fields {sorted(missing)}")

        backend = str(raw_ds["download_backend"])
        if backend not in VALID_BACKENDS:
            raise ValueError(f"{dataset_id}: invalid download_backend {backend!r}")

        priority = str(raw_ds["priority"])
        if priority not in VALID_PRIORITIES:
            raise ValueError(f"{dataset_id}: invalid priority {priority!r}")

        raw_splits = raw_ds["splits"]
        if not isinstance(raw_splits, dict) or not raw_splits:
            raise ValueError(f"{dataset_id}: 'splits' must be a non-empty mapping")

        splits: dict[str, SplitSpec] = {}
        seen_aliases: set[str] = set()
        for split_name, raw_split in raw_splits.items():
            split_spec = _validate_and_build_split(dataset_id, backend, split_name, raw_split)
            for alias in split_spec.aliases:
                if alias in raw_splits or alias in seen_aliases:
                    raise ValueError(f"{dataset_id}.{split_name}: duplicate or conflicting alias {alias!r}")
                seen_aliases.add(alias)
            splits[split_name] = split_spec

        datasets[dataset_id] = DatasetSpec(
            id=str(dataset_id),
            name=str(raw_ds["name"]),
            version=str(raw_ds["version"]),
            homepage=str(raw_ds["homepage"]),
            tasks=tuple(str(t) for t in raw_ds["tasks"]),
            license=str(raw_ds["license"]),
            license_url=str(raw_ds["license_url"]),
            redistribution_allowed=bool(raw_ds["redistribution_allowed"]),
            annotation_format=str(raw_ds["annotation_format"]),
            storage_subdir=str(raw_ds["storage_subdir"]),
            download_backend=backend,
            partial_download_supported=bool(raw_ds["partial_download_supported"]),
            priority=priority,
            citation=str(raw_ds["citation"]).strip(),
            splits=splits,
        )

    return DatasetRegistry(schema_version=schema_version, registry_path=path, datasets=datasets)
