"""Official dataset downloader with resume, integrity checks, and safe extraction."""

from __future__ import annotations

import hashlib
import json
import os
import posixpath
import shutil
import tarfile
import tempfile
import time
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Sequence

import requests
from tqdm import tqdm

from cvwb.datasets.registry import DatasetRegistry, DatasetSpec, SplitSpec, load_registry
from cvwb.env import bootstrap

MANIFEST_FILENAME = ".cvwb_manifest.json"
ARCHIVES_SUBDIR = "archives"
DEFAULT_CHUNK_SIZE = 1024 * 1024
DEFAULT_TIMEOUT_SECONDS = 60
DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BACKOFF_SECONDS = 1.0
DEFAULT_CONFIRM_THRESHOLD_BYTES = 2 * 1024 * 1024 * 1024

WINDOWS_RESERVED_NAMES: frozenset[str] = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)


class DownloadError(RuntimeError):
    """Base exception for dataset download and extraction errors."""


class ChecksumMismatchError(DownloadError):
    """Raised when a downloaded file fails size or hash verification."""


class InsufficientDiskSpaceError(DownloadError):
    """Raised when target storage lacks required free disk space."""


class ConfirmationRequiredError(DownloadError):
    """Raised when planned download exceeds threshold without explicit confirmation."""


class PathTraversalError(DownloadError):
    """Raised when an archive member attempts to write outside or use unsafe OS names."""


@dataclass
class SplitResult:
    """Outcome summary for a single dataset split operation."""

    dataset_id: str
    split_name: str
    status: str
    archive_path: Path | None = None
    extracted_path: Path | None = None
    size_bytes: int | None = None
    observed_sha256: str | None = None
    message: str = ""


@dataclass
class DownloadPlan:
    """Summary of planned dataset split operations."""

    items: list[tuple[DatasetSpec, SplitSpec]] = field(default_factory=list)
    total_compressed_bytes: int = 0
    total_uncompressed_bytes: int = 0


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def compute_file_hashes(
    path: Path,
    algorithms: Sequence[str],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> dict[str, str]:
    """Compute one or more hexadecimal digests in a single streaming read."""
    unique_algs = tuple(dict.fromkeys(alg.lower() for alg in algorithms))
    hashers = {alg: hashlib.new(alg) for alg in unique_algs}
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            for hasher in hashers.values():
                hasher.update(chunk)
    return {alg: hasher.hexdigest() for alg, hasher in hashers.items()}


def compute_file_hash(
    path: Path,
    algorithm: str = "sha256",
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> str:
    """Stream-compute hexadecimal digest of a local file."""
    return compute_file_hashes(path, (algorithm,), chunk_size=chunk_size)[algorithm.lower()]


def load_manifest(dataset_dir: Path) -> dict[str, Any]:
    """Load dataset manifest JSON if present, otherwise return empty structure."""
    manifest_path = dataset_dir / MANIFEST_FILENAME
    if not manifest_path.is_file():
        return {"splits": {}}
    with manifest_path.open("r", encoding="utf-8") as handle:
        loaded = json.load(handle)
    if not isinstance(loaded, dict):
        return {"splits": {}}
    loaded.setdefault("splits", {})
    return loaded


def save_manifest(dataset_dir: Path, manifest: dict[str, Any]) -> Path:
    """Atomically write dataset manifest JSON to disk."""
    dataset_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = dataset_dir / MANIFEST_FILENAME
    fd, tmp_name = tempfile.mkstemp(prefix=".cvwb_manifest_", suffix=".tmp", dir=str(dataset_dir))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(tmp_path, manifest_path)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return manifest_path


def _nearest_existing_parent(path: Path) -> Path:
    current = path.resolve()
    while not current.exists():
        parent = current.parent
        if parent == current:
            break
        current = parent
    return current


def check_disk_space(target_dir: Path, required_bytes: int, safety_margin: float = 1.1) -> int:
    """Verify sufficient free space exists on the filesystem hosting target_dir."""
    probe = _nearest_existing_parent(target_dir)
    usage = shutil.disk_usage(probe)
    needed = int(required_bytes * safety_margin)
    if usage.free < needed:
        raise InsufficientDiskSpaceError(
            f"Insufficient disk space at {probe}: free={usage.free / (1024**3):.2f} GiB, "
            f"required={needed / (1024**3):.2f} GiB"
        )
    return usage.free


def _parse_content_range_start(header_value: str | None) -> tuple[int, int | None] | None:
    """Parse HTTP Content-Range header 'bytes <start>-<end>/<total|*>'."""
    if not header_value:
        return None
    text = header_value.strip()
    if not text.lower().startswith("bytes "):
        return None
    body = text[6:].strip()
    if "/" not in body or "-" not in body:
        return None
    range_part, total_part = body.split("/", 1)
    start_str, _end_str = range_part.split("-", 1)
    try:
        start = int(start_str)
        total = None if total_part.strip() == "*" else int(total_part.strip())
    except ValueError:
        return None
    return start, total


def verify_archive_integrity(
    archive_path: Path,
    split: SplitSpec,
    manifest_entry: dict[str, Any] | None = None,
    *,
    force_rehash: bool = False,
) -> tuple[bool, str, str | None]:
    """Verify archive size and published or manifest-recorded checksum.

    When force_rehash is False and the manifest records verified=True with matching
    size_bytes and mtime_ns, returns immediately without re-reading the file.
    Returns (is_valid, reason, observed_sha256).
    """
    if not archive_path.is_file():
        return False, "archive missing", None

    stat = archive_path.stat()
    actual_size = stat.st_size
    if split.size_bytes is not None and actual_size != split.size_bytes:
        return (
            False,
            f"size mismatch: expected {split.size_bytes} bytes, got {actual_size}",
            None,
        )

    if (
        not force_rehash
        and manifest_entry
        and manifest_entry.get("verified") is True
        and manifest_entry.get("observed_sha256")
        and manifest_entry.get("size_bytes") == actual_size
        and manifest_entry.get("mtime_ns") == stat.st_mtime_ns
    ):
        return (
            True,
            "verified via manifest stat cache",
            str(manifest_entry["observed_sha256"]),
        )

    if split.checksum_type and split.checksum:
        alg = split.checksum_type.lower()
        algorithms = (alg,) if alg == "sha256" else (alg, "sha256")
        digests = compute_file_hashes(archive_path, algorithms)
        actual_hash = digests[alg]
        if actual_hash.lower() != split.checksum.lower():
            return (
                False,
                f"{split.checksum_type} mismatch: expected {split.checksum}, got {actual_hash}",
                None,
            )
        return True, f"verified official {split.checksum_type}", digests["sha256"]

    observed_sha256 = compute_file_hashes(archive_path, ("sha256",))["sha256"]
    recorded_sha256 = manifest_entry.get("observed_sha256") if manifest_entry else None
    if recorded_sha256 and observed_sha256.lower() != str(recorded_sha256).lower():
        return (
            False,
            f"observed sha256 mismatch: manifest has {recorded_sha256}, got {observed_sha256}",
            observed_sha256,
        )
    return True, "verified size and observed sha256", observed_sha256


def is_split_extracted(
    dataset_dir: Path,
    split: SplitSpec,
    manifest_entry: dict[str, Any] | None,
) -> bool:
    """Return True if split extraction marker is recorded and extract_root exists."""
    if split.extract_mode == "manual_multipart":
        return False
    if not manifest_entry or not manifest_entry.get("extracted"):
        return False
    target = (dataset_dir / split.extract_to / split.extract_root).resolve()
    return target.exists()


def _validate_windows_path_parts(parts: Sequence[str], raw_name: str) -> None:
    for part in parts:
        if ":" in part:
            raise PathTraversalError(f"Colon / NTFS ADS archive member rejected: {raw_name!r}")
        if part.endswith(".") or part.endswith(" "):
            raise PathTraversalError(
                f"Trailing dot/space archive member rejected on Windows: {raw_name!r}"
            )
        stem = part.split(".", 1)[0].upper()
        if stem in WINDOWS_RESERVED_NAMES:
            raise PathTraversalError(
                f"Windows reserved device name in archive rejected: {raw_name!r}"
            )


def _normalize_member_relpath(raw_name: str, strip_prefix: str | None) -> Path | None:
    """Validate an archive member path and optionally strip a leading prefix."""
    normalized = raw_name.replace("\\", "/")
    if not normalized or normalized.startswith("/") or normalized.startswith("//"):
        raise PathTraversalError(f"Absolute archive member path rejected: {raw_name!r}")

    pure = PurePosixPath(normalized)
    parts = pure.parts
    if any(part == ".." for part in parts):
        raise PathTraversalError(f"Parent traversal archive member rejected: {raw_name!r}")
    _validate_windows_path_parts(parts, raw_name)

    clean = posixpath.normpath(normalized)
    if clean in (".", "") or clean.startswith("../") or clean == "..":
        if normalized.endswith("/") and clean == ".":
            return None
        raise PathTraversalError(f"Unsafe archive member path rejected: {raw_name!r}")

    if strip_prefix:
        prefix_clean = strip_prefix.replace("\\", "/").strip("/")
        if clean == prefix_clean:
            return None
        if clean.startswith(prefix_clean + "/"):
            clean = clean[len(prefix_clean) + 1 :]
        if not clean:
            return None

    clean_parts = clean.split("/")
    _validate_windows_path_parts(clean_parts, raw_name)
    return Path(*clean_parts)


def _ensure_within_root(dest_root: Path, rel_path: Path) -> Path:
    root_resolved = dest_root.resolve()
    candidate = (root_resolved / rel_path).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as exc:
        raise PathTraversalError(
            f"Archive member resolves outside destination root: {rel_path}"
        ) from exc
    return candidate


def extract_archive(archive_path: Path, dataset_dir: Path, split: SplitSpec) -> Path | None:
    """Safely extract tar or zip archives while preventing path traversal and double-nesting."""
    if split.extract_mode == "none":
        return (dataset_dir / split.extract_to / split.extract_root).resolve()

    if split.extract_mode == "manual_multipart":
        return None

    dest_root = (dataset_dir / split.extract_to).resolve()
    dest_root.mkdir(parents=True, exist_ok=True)

    if split.extract_mode == "zip":
        with zipfile.ZipFile(archive_path, "r") as zf:
            for info in zf.infolist():
                if info.is_dir():
                    rel = _normalize_member_relpath(info.filename, split.strip_prefix)
                    if rel is not None:
                        target_dir = _ensure_within_root(dest_root, rel)
                        target_dir.mkdir(parents=True, exist_ok=True)
                    continue

                rel = _normalize_member_relpath(info.filename, split.strip_prefix)
                if rel is None:
                    continue
                target_file = _ensure_within_root(dest_root, rel)
                target_file.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info, "r") as src, target_file.open("wb") as dst:
                    shutil.copyfileobj(src, dst, length=DEFAULT_CHUNK_SIZE)

    elif split.extract_mode == "tar":
        with tarfile.open(archive_path, "r:*") as tf:
            members = tf.getmembers()
            for member in members:
                if member.issym() or member.islnk():
                    raise PathTraversalError(
                        f"Symlink/hardlink archive member rejected: {member.name!r}"
                    )
                if not (member.isdir() or member.isfile()):
                    raise PathTraversalError(
                        f"Unsupported special archive member rejected: {member.name!r}"
                    )
                rel = _normalize_member_relpath(member.name, split.strip_prefix)
                if rel is None:
                    continue
                target_path = _ensure_within_root(dest_root, rel)
                if member.isdir():
                    target_path.mkdir(parents=True, exist_ok=True)
                else:
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    extracted_obj = tf.extractfile(member)
                    if extracted_obj is None:
                        continue
                    with extracted_obj as src, target_path.open("wb") as dst:
                        shutil.copyfileobj(src, dst, length=DEFAULT_CHUNK_SIZE)
    else:
        raise DownloadError(f"Unsupported extract_mode {split.extract_mode!r}")

    return (dest_root / split.extract_root).resolve()


def _stream_single_url(
    url: str,
    part_path: Path,
    expected_size: int | None,
    timeout: int,
    progress: bool,
    desc: str,
) -> None:
    part_path.parent.mkdir(parents=True, exist_ok=True)

    existing_size = part_path.stat().st_size if part_path.is_file() else 0
    if expected_size is not None and existing_size > expected_size:
        part_path.unlink(missing_ok=True)
        existing_size = 0

    headers: dict[str, str] = {"Accept-Encoding": "identity"}
    if existing_size > 0:
        headers["Range"] = f"bytes={existing_size}-"

    with requests.get(url, headers=headers, stream=True, timeout=timeout) as resp:
        if resp.status_code == 416 and existing_size > 0:
            part_path.unlink(missing_ok=True)
            _stream_single_url(url, part_path, expected_size, timeout, progress, desc)
            return

        resp.raise_for_status()

        if existing_size > 0 and resp.status_code == 206:
            parsed = _parse_content_range_start(resp.headers.get("Content-Range"))
            if parsed is None or parsed[0] != existing_size or (
                expected_size is not None and parsed[1] is not None and parsed[1] != expected_size
            ):
                part_path.unlink(missing_ok=True)
                _stream_single_url(url, part_path, expected_size, timeout, progress, desc)
                return
            mode = "ab"
            initial = existing_size
            total = parsed[1] if parsed[1] is not None else expected_size
        else:
            mode = "wb"
            initial = 0
            content_len = resp.headers.get("Content-Length")
            total = int(content_len) if content_len and content_len.isdigit() else expected_size

        with (
            part_path.open(mode) as out_handle,
            tqdm(
                total=total,
                initial=initial,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=desc,
                disable=not progress,
            ) as pbar,
        ):
            for chunk in resp.iter_content(chunk_size=DEFAULT_CHUNK_SIZE):
                if chunk:
                    out_handle.write(chunk)
                    pbar.update(len(chunk))


def download_http_file(
    split: SplitSpec,
    archive_path: Path,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    progress: bool = True,
    max_retries: int = DEFAULT_MAX_RETRIES,
    retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
) -> tuple[str, str]:
    """Download an HTTP split with resume, retries, mirror fallback, verification, and atomic replace.

    Returns (source_url_used, observed_sha256).
    """
    if not split.url:
        raise DownloadError(f"Split {split.name!r} has no HTTP url")

    part_path = archive_path.with_name(archive_path.name + ".part")
    archive_path.parent.mkdir(parents=True, exist_ok=True)

    if (
        part_path.is_file()
        and split.size_bytes is not None
        and part_path.stat().st_size == split.size_bytes
    ):
        ok, _, observed_sha256 = verify_archive_integrity(
            part_path, split, manifest_entry=None, force_rehash=True
        )
        if ok and observed_sha256 is not None:
            os.replace(part_path, archive_path)
            return split.url, observed_sha256
        part_path.unlink(missing_ok=True)

    candidate_urls = [split.url]
    if split.mirror_url:
        candidate_urls.append(split.mirror_url)

    attempts = max(1, int(max_retries))
    last_error: Exception | None = None
    used_url: str | None = None

    for url_idx, candidate in enumerate(candidate_urls):
        if url_idx > 0 and not split.checksum:
            part_path.unlink(missing_ok=True)

        for attempt in range(1, attempts + 1):
            try:
                _stream_single_url(
                    url=candidate,
                    part_path=part_path,
                    expected_size=split.size_bytes,
                    timeout=timeout,
                    progress=progress,
                    desc=split.filename or split.name,
                )
                used_url = candidate
                break
            except requests.RequestException as exc:
                last_error = exc
                if attempt < attempts and retry_backoff_seconds > 0:
                    time.sleep(retry_backoff_seconds * attempt)
        if used_url is not None:
            break

    if used_url is None:
        raise DownloadError(
            f"Failed to download {split.filename or split.name} from all candidate URLs: {last_error}"
        ) from last_error

    ok, reason, observed_sha256 = verify_archive_integrity(
        part_path, split, manifest_entry=None, force_rehash=True
    )
    if not ok or observed_sha256 is None:
        part_path.unlink(missing_ok=True)
        raise ChecksumMismatchError(f"Integrity verification failed for {split.name}: {reason}")

    os.replace(part_path, archive_path)
    return used_url, observed_sha256


def _download_huggingface_file(
    split: SplitSpec,
    archive_path: Path,
) -> tuple[str, str]:
    """Download a Hugging Face Hub dataset archive directly into archive_path.parent."""
    bootstrap(create_dirs=True)
    from huggingface_hub import hf_hub_download

    if not split.repo_id or not split.filename:
        raise DownloadError(f"Hugging Face split {split.name!r} missing repo_id or filename")

    archive_path.parent.mkdir(parents=True, exist_ok=True)
    downloaded_file = Path(
        hf_hub_download(
            repo_id=split.repo_id,
            filename=split.filename,
            repo_type=split.repo_type or "dataset",
            local_dir=str(archive_path.parent),
        )
    )

    ok, reason, observed_sha256 = verify_archive_integrity(
        downloaded_file, split, manifest_entry=None, force_rehash=True
    )
    if not ok or observed_sha256 is None:
        downloaded_file.unlink(missing_ok=True)
        raise ChecksumMismatchError(f"Integrity verification failed for {split.name}: {reason}")

    if downloaded_file.resolve() != archive_path.resolve():
        os.replace(downloaded_file, archive_path)
    return f"hf://{split.repo_id}/{split.filename}", observed_sha256


def _normalize_classes(classes: Sequence[str] | None) -> list[str] | None:
    if not classes:
        return None
    return sorted(str(c) for c in classes)


def _download_fiftyone_split(
    dataset: DatasetSpec,
    split: SplitSpec,
    dataset_dir: Path,
    classes: Sequence[str] | None = None,
    max_samples: int | None = None,
) -> Path:
    """Download an Open Images V7 split via FiftyOne Zoo into explicit dataset_dir."""
    bootstrap(create_dirs=True)
    import fiftyone.zoo as foz

    if not split.zoo_dataset or not split.zoo_split:
        raise DownloadError(f"FiftyOne split {split.name!r} missing zoo_dataset or zoo_split")

    dataset_dir.mkdir(parents=True, exist_ok=True)
    effective_max_samples = max_samples if max_samples is not None else split.default_max_samples
    kwargs: dict[str, Any] = {
        "split": split.zoo_split,
        "dataset_dir": str(dataset_dir),
        "label_types": list(split.label_types),
    }
    if classes:
        kwargs["classes"] = list(classes)
    if effective_max_samples is not None:
        kwargs["max_samples"] = int(effective_max_samples)

    foz.load_zoo_dataset(split.zoo_dataset, **kwargs)
    return (dataset_dir / split.extract_root).resolve()


class DatasetDownloader:
    """High-level coordinator for registry-driven dataset acquisition and verification."""

    def __init__(
        self,
        registry: DatasetRegistry | None = None,
        data_root: Path | str | None = None,
        confirm_threshold_bytes: int = DEFAULT_CONFIRM_THRESHOLD_BYTES,
        timeout: int = DEFAULT_TIMEOUT_SECONDS,
        progress: bool = True,
        max_retries: int = DEFAULT_MAX_RETRIES,
        retry_backoff_seconds: float = DEFAULT_RETRY_BACKOFF_SECONDS,
    ) -> None:
        self.registry = registry or load_registry()
        if data_root is not None:
            self.data_root = Path(data_root).expanduser().resolve()
        else:
            cfg = bootstrap(create_dirs=True)
            self.data_root = cfg.paths.data_root
        self.confirm_threshold_bytes = confirm_threshold_bytes
        self.timeout = timeout
        self.progress = progress
        self.max_retries = max_retries
        self.retry_backoff_seconds = retry_backoff_seconds

    def build_plan(
        self,
        selections: Sequence[tuple[DatasetSpec, Sequence[SplitSpec]]],
    ) -> DownloadPlan:
        """Compute total download and extraction footprints for requested splits."""
        plan = DownloadPlan()
        for dataset, splits in selections:
            for split in splits:
                plan.items.append((dataset, split))
                plan.total_compressed_bytes += split.estimated_compressed_bytes
                plan.total_uncompressed_bytes += split.estimated_uncompressed_bytes
        return plan

    def _check_split_readiness(
        self,
        dataset: DatasetSpec,
        split: SplitSpec,
        manifest: dict[str, Any],
        *,
        extract: bool,
        force_rehash: bool,
        classes: Sequence[str] | None = None,
        max_samples: int | None = None,
    ) -> tuple[bool, bool, str, Path | None, str | None]:
        """Assess split state.

        Returns (fully_ready, archive_valid, reason, archive_path, observed_sha256).
        """
        dataset_dir = dataset.dataset_dir(self.data_root)
        entry = manifest.get("splits", {}).get(split.name)

        if dataset.download_backend == "fiftyone_zoo":
            extracted_ok = is_split_extracted(dataset_dir, split, entry)
            if not extracted_ok or not entry:
                return False, False, "not yet downloaded via fiftyone_zoo", None, None
            requested_classes = _normalize_classes(classes)
            requested_max = max_samples if max_samples is not None else split.default_max_samples
            recorded_classes = _normalize_classes(entry.get("classes"))
            recorded_max = entry.get("max_samples")
            if requested_classes != recorded_classes or requested_max != recorded_max:
                return (
                    False,
                    False,
                    "requested FiftyOne filters differ from manifest",
                    None,
                    None,
                )
            return True, True, "already present in dataset_dir", None, None

        if not split.filename:
            raise DownloadError(f"Split {dataset.id}.{split.name} is missing filename")

        archive_path = dataset_dir / ARCHIVES_SUBDIR / split.filename
        ok, reason, observed_sha = verify_archive_integrity(
            archive_path,
            split,
            manifest_entry=entry,
            force_rehash=force_rehash,
        )
        if not ok:
            return False, False, reason, archive_path, observed_sha

        if extract and split.extract_mode not in ("none", "manual_multipart"):
            if not is_split_extracted(dataset_dir, split, entry):
                return False, True, "archive verified; extraction pending", archive_path, observed_sha

        return True, True, reason, archive_path, observed_sha

    def execute(
        self,
        selections: Sequence[tuple[DatasetSpec, Sequence[SplitSpec]]],
        *,
        yes: bool = False,
        dry_run: bool = False,
        verify_only: bool = False,
        extract: bool = True,
        force: bool = False,
        classes: Sequence[str] | None = None,
        max_samples: int | None = None,
    ) -> list[SplitResult]:
        """Download, verify, and safely extract requested dataset splits."""
        plan = self.build_plan(selections)
        results: list[SplitResult] = []

        if verify_only:
            for dataset, split in plan.items:
                dataset_dir = dataset.dataset_dir(self.data_root)
                manifest = load_manifest(dataset_dir)
                ready, _, reason, archive_path, observed_sha = self._check_split_readiness(
                    dataset,
                    split,
                    manifest,
                    extract=extract,
                    force_rehash=True,
                    classes=classes,
                    max_samples=max_samples,
                )
                results.append(
                    SplitResult(
                        dataset_id=dataset.id,
                        split_name=split.name,
                        status="verified" if ready else "missing_or_invalid",
                        archive_path=archive_path,
                        extracted_path=(dataset_dir / split.extract_to / split.extract_root).resolve(),
                        size_bytes=split.size_bytes,
                        observed_sha256=observed_sha,
                        message=reason,
                    )
                )
            return results

        if dry_run:
            for dataset, split in plan.items:
                dataset_dir = dataset.dataset_dir(self.data_root)
                archive_path = (
                    dataset_dir / ARCHIVES_SUBDIR / split.filename if split.filename else None
                )
                results.append(
                    SplitResult(
                        dataset_id=dataset.id,
                        split_name=split.name,
                        status="dry_run",
                        archive_path=archive_path,
                        extracted_path=(dataset_dir / split.extract_to / split.extract_root).resolve(),
                        size_bytes=split.size_bytes,
                        message=f"planned via {dataset.download_backend}",
                    )
                )
            return results

        manifests_by_dataset: dict[str, dict[str, Any]] = {}
        readiness_cache: dict[tuple[str, str], tuple[bool, bool, str, Path | None, str | None]] = {}
        pending_compressed = 0
        pending_uncompressed = 0

        for dataset, split in plan.items:
            if dataset.id not in manifests_by_dataset:
                manifests_by_dataset[dataset.id] = load_manifest(dataset.dataset_dir(self.data_root))
            manifest = manifests_by_dataset[dataset.id]

            if force:
                archive_path = (
                    dataset.dataset_dir(self.data_root) / ARCHIVES_SUBDIR / split.filename
                    if split.filename
                    else None
                )
                state = (False, False, "forced re-download", archive_path, None)
            else:
                state = self._check_split_readiness(
                    dataset,
                    split,
                    manifest,
                    extract=extract,
                    force_rehash=False,
                    classes=classes,
                    max_samples=max_samples,
                )

            readiness_cache[(dataset.id, split.name)] = state
            ready, archive_valid, _, _, _ = state
            if not ready:
                if not archive_valid:
                    pending_compressed += split.estimated_compressed_bytes
                if extract and split.extract_mode not in ("none", "manual_multipart"):
                    pending_uncompressed += split.estimated_uncompressed_bytes

        if pending_compressed > self.confirm_threshold_bytes and not yes:
            raise ConfirmationRequiredError(
                f"Planned download size ({pending_compressed / (1024**3):.2f} GiB) exceeds "
                f"confirmation threshold ({self.confirm_threshold_bytes / (1024**3):.2f} GiB). "
                "Re-run with --yes to proceed."
            )

        required_total = pending_compressed + pending_uncompressed
        if required_total > 0:
            check_disk_space(self.data_root, required_total)

        for dataset, split in plan.items:
            manifest = manifests_by_dataset[dataset.id]
            state = readiness_cache[(dataset.id, split.name)]
            results.append(
                self._process_split(
                    dataset=dataset,
                    split=split,
                    manifest=manifest,
                    readiness_state=state,
                    extract=extract,
                    classes=classes,
                    max_samples=max_samples,
                )
            )
        return results

    def _process_split(
        self,
        dataset: DatasetSpec,
        split: SplitSpec,
        *,
        manifest: dict[str, Any],
        readiness_state: tuple[bool, bool, str, Path | None, str | None],
        extract: bool,
        classes: Sequence[str] | None,
        max_samples: int | None,
    ) -> SplitResult:
        dataset_dir = dataset.dataset_dir(self.data_root)
        manifest["dataset_id"] = dataset.id
        manifest["version"] = dataset.version

        ready, archive_valid, reason, archive_path, observed_sha256 = readiness_state
        if ready:
            return SplitResult(
                dataset_id=dataset.id,
                split_name=split.name,
                status="skipped",
                archive_path=archive_path,
                extracted_path=(dataset_dir / split.extract_to / split.extract_root).resolve(),
                size_bytes=split.size_bytes,
                observed_sha256=observed_sha256,
                message=f"already verified ({reason})",
            )

        if dataset.download_backend == "fiftyone_zoo":
            extracted_path = _download_fiftyone_split(
                dataset=dataset,
                split=split,
                dataset_dir=dataset_dir,
                classes=classes,
                max_samples=max_samples,
            )
            manifest["splits"][split.name] = {
                "zoo_dataset": split.zoo_dataset,
                "zoo_split": split.zoo_split,
                "classes": _normalize_classes(classes),
                "max_samples": max_samples if max_samples is not None else split.default_max_samples,
                "verified": True,
                "extracted": True,
                "extract_root": split.extract_root,
                "updated_at": _utc_now_iso(),
            }
            save_manifest(dataset_dir, manifest)
            return SplitResult(
                dataset_id=dataset.id,
                split_name=split.name,
                status="downloaded",
                extracted_path=extracted_path,
                message="downloaded via fiftyone_zoo",
            )

        if dataset.download_backend == "manual_auth":
            raise DownloadError(
                f"Dataset {dataset.id!r} requires manual portal authentication at {dataset.homepage}"
            )

        if not split.filename or archive_path is None:
            raise DownloadError(f"Split {dataset.id}.{split.name} is missing archive filename")

        source_used: str = split.url or f"hf://{split.repo_id}/{split.filename}"
        if not archive_valid:
            if dataset.download_backend == "http":
                source_used, observed_sha256 = download_http_file(
                    split=split,
                    archive_path=archive_path,
                    timeout=self.timeout,
                    progress=self.progress,
                    max_retries=self.max_retries,
                    retry_backoff_seconds=self.retry_backoff_seconds,
                )
            elif dataset.download_backend == "huggingface":
                source_used, observed_sha256 = _download_huggingface_file(
                    split=split,
                    archive_path=archive_path,
                )
            else:
                raise DownloadError(f"Unsupported backend {dataset.download_backend!r}")

        extracted_path: Path | None = None
        extracted_flag = False
        manual_note = ""

        if extract:
            if split.extract_mode == "manual_multipart":
                manual_note = (
                    "Multi-volume ZIP archive cannot be extracted by Python zipfile. "
                    f'Extract manually with 7-Zip: 7z x "{archive_path}" -o"{dataset_dir}" '
                    f'or merge via: zip -s 0 "{archive_path}" --out merged.zip'
                )
            else:
                extracted_path = extract_archive(archive_path, dataset_dir, split)
                extracted_flag = True

        archive_stat = archive_path.stat()
        manifest["splits"][split.name] = {
            "filename": split.filename,
            "size_bytes": archive_stat.st_size,
            "mtime_ns": archive_stat.st_mtime_ns,
            "verified": True,
            "checksum_type": split.checksum_type,
            "expected_checksum": split.checksum,
            "observed_sha256": observed_sha256,
            "source_url": source_used,
            "extracted": extracted_flag,
            "manual_extraction_required": split.extract_mode == "manual_multipart",
            "extract_root": split.extract_root,
            "updated_at": _utc_now_iso(),
        }
        save_manifest(dataset_dir, manifest)

        status = "downloaded_manual_extract" if split.extract_mode == "manual_multipart" else "downloaded"
        return SplitResult(
            dataset_id=dataset.id,
            split_name=split.name,
            status=status,
            archive_path=archive_path,
            extracted_path=extracted_path,
            size_bytes=archive_stat.st_size,
            observed_sha256=observed_sha256,
            message=manual_note or "downloaded and verified",
        )
