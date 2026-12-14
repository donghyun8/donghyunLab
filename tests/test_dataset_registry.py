"""Tests for dataset registry schema validation, HTTP resume, integrity, and safe extraction."""

from __future__ import annotations

import hashlib
import io
import sys
import tarfile
import threading
import types
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from cvwb.datasets import (
    ARCHIVES_SUBDIR,
    ChecksumMismatchError,
    ConfirmationRequiredError,
    DatasetDownloader,
    DatasetSpec,
    InsufficientDiskSpaceError,
    PathTraversalError,
    SplitSpec,
    compute_file_hashes,
    download_http_file,
    extract_archive,
    load_manifest,
    load_registry,
)
from cvwb.datasets import downloader as downloader_mod


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in entries.items():
            zf.writestr(name, content)
    return buf.getvalue()


def _make_tar_gz_bytes(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, content in entries.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            tf.addfile(info, io.BytesIO(content))
    return buf.getvalue()


class _MockFileServer:
    """In-process HTTP server supporting configurable Range 206, Range-ignored 200, and 500."""

    def __init__(
        self,
        payloads: dict[str, bytes],
        *,
        support_range: bool = True,
        fail_paths: set[str] | None = None,
    ) -> None:
        self.payloads = payloads
        self.support_range = support_range
        self.fail_paths = fail_paths or set()
        self.requests_log: list[tuple[str, str | None, str | None]] = []

        parent = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                range_hdr = self.headers.get("Range")
                accept_enc = self.headers.get("Accept-Encoding")
                parent.requests_log.append((self.path, range_hdr, accept_enc))

                if self.path in parent.fail_paths:
                    self.send_response(500)
                    self.end_headers()
                    return

                data = parent.payloads.get(self.path)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return

                if range_hdr and parent.support_range and range_hdr.startswith("bytes="):
                    start_str = range_hdr[len("bytes=") :].split("-", 1)[0]
                    start = int(start_str)
                    if start >= len(data):
                        self.send_response(416)
                        self.end_headers()
                        return
                    chunk = data[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data) - 1}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    return

                self.send_response(200)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address
        return f"http://{host}:{port}"

    def __enter__(self) -> _MockFileServer:
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(timeout=5)


def test_registry_schema_and_priority_set() -> None:
    registry = load_registry()
    assert registry.schema_version == "1.1"
    assert len(registry.datasets) == 12

    expected_ids = {
        "cifar10",
        "cifar100",
        "cifar10_c",
        "imagenette_320",
        "coco2017",
        "pascal_voc",
        "mot17",
        "davis2017",
        "bop_lm",
        "bop_ycbv",
        "bop_tless",
        "open_images_v7",
    }
    assert set(registry.datasets.keys()) == expected_ids

    for spec in registry.datasets.values():
        for split in spec.splits.values():
            if spec.download_backend == "http":
                assert split.url and split.filename
                assert isinstance(split.size_bytes, int) and split.size_bytes > 0
            elif spec.download_backend == "huggingface":
                assert split.repo_id and split.filename and split.allow_patterns
                assert isinstance(split.size_bytes, int) and split.size_bytes > 0
            elif spec.download_backend == "fiftyone_zoo":
                assert split.zoo_dataset and split.zoo_split and split.label_types
                assert split.size_bytes is None

    priority = registry.priority_selections()
    priority_pairs = {(ds.id, sp.name) for ds, splits in priority for sp in splits}
    assert priority_pairs == {
        ("cifar10", "all"),
        ("cifar100", "all"),
        ("imagenette_320", "all"),
        ("coco2017", "val2017"),
        ("coco2017", "annotations_trainval2017"),
    }

    priority_bytes = sum(sp.size_bytes or 0 for _, splits in priority for sp in splits)
    assert 1.5 * 1024**3 < priority_bytes < 2.0 * 1024**3


def test_split_alias_and_multipart_expansion() -> None:
    registry = load_registry()

    coco = registry.get("coco2017")
    assert coco.resolve_split_name("annotations") == "annotations_trainval2017"
    expanded_coco = coco.expand_splits(["val2017", "annotations"])
    assert [s.name for s in expanded_coco] == ["val2017", "annotations_trainval2017"]

    ycbv = registry.get("bop_ycbv")
    expanded_ycbv = ycbv.expand_splits(["train_real_zip"])
    assert [s.name for s in expanded_ycbv] == ["train_real_z01", "train_real_zip"]


def test_http_resume_206_identity_encoding_and_mirror_fallback(tmp_path: Path) -> None:
    payload = _make_zip_bytes({"sample/hello.txt": b"hello world" * 100})
    md5_hex = hashlib.md5(payload).hexdigest()

    with _MockFileServer({"/sample.zip": payload}, support_range=True) as server:
        split = SplitSpec(
            name="sample",
            url=f"{server.base_url}/sample.zip",
            filename="sample.zip",
            size_bytes=len(payload),
            compressed_size_mib=len(payload) / (1024 * 1024),
            uncompressed_size_mib=0.01,
            checksum_type="md5",
            checksum=md5_hex,
            extract_mode="zip",
            extract_to=".",
            strip_prefix=None,
            extract_root="sample",
            default_download=True,
            description="resume test",
        )
        archive_path = tmp_path / "sample.zip"
        part_path = tmp_path / "sample.zip.part"
        split_offset = len(payload) // 2
        part_path.write_bytes(payload[:split_offset])

        used_url, observed_sha = download_http_file(
            split, archive_path, progress=False, retry_backoff_seconds=0.0
        )
        assert used_url == split.url
        assert observed_sha == hashlib.sha256(payload).hexdigest()
        assert archive_path.read_bytes() == payload
        assert not part_path.exists()
        assert server.requests_log[-1] == ("/sample.zip", f"bytes={split_offset}-", "identity")

    with _MockFileServer(
        {"/mirror.zip": payload}, support_range=True, fail_paths={"/primary.zip"}
    ) as server:
        split = SplitSpec(
            name="fallback",
            url=f"{server.base_url}/primary.zip",
            mirror_url=f"{server.base_url}/mirror.zip",
            filename="fallback.zip",
            size_bytes=len(payload),
            compressed_size_mib=len(payload) / (1024 * 1024),
            uncompressed_size_mib=0.01,
            checksum_type="md5",
            checksum=md5_hex,
            extract_mode="zip",
            extract_to=".",
            strip_prefix=None,
            extract_root="sample",
            default_download=False,
            description="mirror test",
        )
        archive_path = tmp_path / "fallback.zip"
        used_url, _ = download_http_file(
            split, archive_path, progress=False, max_retries=2, retry_backoff_seconds=0.0
        )
        assert used_url == split.mirror_url
        assert archive_path.read_bytes() == payload
        primary_hits = [r for r in server.requests_log if r[0] == "/primary.zip"]
        assert len(primary_hits) == 2


def test_complete_part_file_verified_without_redownload(tmp_path: Path) -> None:
    payload = b"already completely downloaded bytes"
    sha256_hex = hashlib.sha256(payload).hexdigest()

    with _MockFileServer({"/done.bin": payload}) as server:
        split = SplitSpec(
            name="done",
            url=f"{server.base_url}/done.bin",
            filename="done.bin",
            size_bytes=len(payload),
            compressed_size_mib=0.001,
            uncompressed_size_mib=0.001,
            checksum_type="sha256",
            checksum=sha256_hex,
            extract_mode="none",
            extract_to=".",
            strip_prefix=None,
            extract_root="done.bin",
            default_download=False,
            description="complete part test",
        )
        archive_path = tmp_path / "done.bin"
        part_path = tmp_path / "done.bin.part"
        part_path.write_bytes(payload)

        download_http_file(split, archive_path, progress=False)
        assert archive_path.read_bytes() == payload
        assert not part_path.exists()
        assert len(server.requests_log) == 0


def test_http_server_ignores_range_returns_200_truncates_part(tmp_path: Path) -> None:
    payload = _make_zip_bytes({"item/data.bin": b"0123456789abcdef" * 50})
    sha256_hex = hashlib.sha256(payload).hexdigest()

    with _MockFileServer({"/no_range.zip": payload}, support_range=False) as server:
        split = SplitSpec(
            name="no_range",
            url=f"{server.base_url}/no_range.zip",
            filename="no_range.zip",
            size_bytes=len(payload),
            compressed_size_mib=len(payload) / (1024 * 1024),
            uncompressed_size_mib=0.01,
            checksum_type="sha256",
            checksum=sha256_hex,
            extract_mode="zip",
            extract_to=".",
            strip_prefix=None,
            extract_root="item",
            default_download=False,
            description="range ignored test",
        )
        archive_path = tmp_path / "no_range.zip"
        part_path = tmp_path / "no_range.zip.part"
        part_path.write_bytes(b"STALE_PARTIAL_BYTES")

        download_http_file(split, archive_path, progress=False)
        assert archive_path.read_bytes() == payload
        assert not part_path.exists()


def test_checksum_mismatch_rejected(tmp_path: Path) -> None:
    payload = b"valid payload bytes"
    with _MockFileServer({"/bad.tar": payload}) as server:
        split = SplitSpec(
            name="bad",
            url=f"{server.base_url}/bad.tar",
            filename="bad.tar",
            size_bytes=len(payload),
            compressed_size_mib=0.001,
            uncompressed_size_mib=0.001,
            checksum_type="md5",
            checksum="0" * 32,
            extract_mode="none",
            extract_to=".",
            strip_prefix=None,
            extract_root="bad.tar",
            default_download=False,
            description="bad hash",
        )
        archive_path = tmp_path / "bad.tar"
        with pytest.raises(ChecksumMismatchError):
            download_http_file(split, archive_path, progress=False)
        assert not archive_path.exists()
        assert not (tmp_path / "bad.tar.part").exists()


def test_observed_sha256_stat_fastpath_and_corruption_detection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _make_zip_bytes({"val_mock/img.txt": b"mock-image-data"})
    hash_calls: list[tuple[Path, tuple[str, ...]]] = []
    real_compute = compute_file_hashes

    def counting_hashes(path: Path, algorithms: Any, chunk_size: int = 1024 * 1024) -> dict[str, str]:
        hash_calls.append((path, tuple(algorithms)))
        return real_compute(path, algorithms, chunk_size=chunk_size)

    monkeypatch.setattr(downloader_mod, "compute_file_hashes", counting_hashes)

    with _MockFileServer({"/mock.zip": payload}) as server:
        split = SplitSpec(
            name="val_mock",
            url=f"{server.base_url}/mock.zip",
            filename="mock.zip",
            size_bytes=len(payload),
            compressed_size_mib=len(payload) / (1024 * 1024),
            uncompressed_size_mib=0.01,
            checksum_type=None,
            checksum=None,
            extract_mode="zip",
            extract_to=".",
            strip_prefix=None,
            extract_root="val_mock",
            default_download=True,
            description="null checksum dedup test",
        )
        dataset = DatasetSpec(
            id="mock_ds",
            name="Mock Dataset",
            version="1.0",
            homepage="http://example.invalid",
            tasks=("testing",),
            license="MIT",
            license_url="http://example.invalid",
            redistribution_allowed=True,
            annotation_format="mock",
            storage_subdir="mock_ds",
            download_backend="http",
            partial_download_supported=False,
            priority="high",
            citation="Mock",
            splits={"val_mock": split},
        )

        downloader = DatasetDownloader(data_root=tmp_path, progress=False)
        first = downloader.execute([(dataset, [split])])
        assert first[0].status == "downloaded"
        assert (tmp_path / "mock_ds" / "val_mock" / "img.txt").read_bytes() == b"mock-image-data"
        assert len(server.requests_log) == 1
        assert len(hash_calls) == 1

        manifest = load_manifest(tmp_path / "mock_ds")
        assert manifest["splits"]["val_mock"]["observed_sha256"] == hashlib.sha256(payload).hexdigest()
        assert manifest["splits"]["val_mock"]["verified"] is True
        assert isinstance(manifest["splits"]["val_mock"]["mtime_ns"], int)

        hash_calls.clear()
        second = downloader.execute([(dataset, [split])])
        assert second[0].status == "skipped"
        assert len(server.requests_log) == 1
        assert len(hash_calls) == 0

        archive_path = tmp_path / "mock_ds" / ARCHIVES_SUBDIR / "mock.zip"
        corrupted = bytearray(archive_path.read_bytes())
        corrupted[-1] ^= 0xFF
        archive_path.write_bytes(bytes(corrupted))

        verify_res = downloader.execute([(dataset, [split])], verify_only=True)
        assert verify_res[0].status == "missing_or_invalid"
        assert "observed sha256 mismatch" in verify_res[0].message
        assert len(hash_calls) == 1


def test_huggingface_backend_uses_local_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _make_zip_bytes({"lm/camera.json": b'{"fx": 572.4}'})
    sha256_hex = hashlib.sha256(payload).hexdigest()
    recorded_calls: list[dict[str, Any]] = []

    def fake_hf_hub_download(**kwargs: Any) -> str:
        recorded_calls.append(kwargs)
        local_dir = Path(kwargs["local_dir"])
        local_dir.mkdir(parents=True, exist_ok=True)
        dest = local_dir / kwargs["filename"]
        dest.write_bytes(payload)
        return str(dest)

    fake_hf_module = types.ModuleType("huggingface_hub")
    fake_hf_module.hf_hub_download = fake_hf_hub_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_module)

    split = SplitSpec(
        name="base",
        repo_id="bop-benchmark/lm",
        repo_type="dataset",
        filename="lm_base.zip",
        allow_patterns=("lm_base.zip",),
        size_bytes=len(payload),
        compressed_size_mib=0.001,
        uncompressed_size_mib=0.001,
        checksum_type="sha256",
        checksum=sha256_hex,
        extract_mode="zip",
        extract_to=".",
        strip_prefix="lm/",
        extract_root="camera.json",
        default_download=False,
        description="hf local_dir test",
    )
    dataset = DatasetSpec(
        id="bop_lm",
        name="BOP LM",
        version="bop19-hf",
        homepage="https://bop.felk.cvut.cz/datasets/",
        tasks=("6d_pose_estimation",),
        license="CC BY 4.0",
        license_url="https://huggingface.co/datasets/bop-benchmark/lm",
        redistribution_allowed=True,
        annotation_format="bop_json_ply",
        storage_subdir="bop/lm",
        download_backend="huggingface",
        partial_download_supported=True,
        priority="medium",
        citation="BOP",
        splits={"base": split},
    )

    downloader = DatasetDownloader(data_root=tmp_path, progress=False)
    res = downloader.execute([(dataset, [split])])
    assert res[0].status == "downloaded"
    expected_archives_dir = (tmp_path / "bop" / "lm" / ARCHIVES_SUBDIR).resolve()
    assert len(recorded_calls) == 1
    assert Path(recorded_calls[0]["local_dir"]).resolve() == expected_archives_dir
    assert (tmp_path / "bop" / "lm" / "camera.json").is_file()
    assert not (tmp_path / "bop" / "lm" / "lm").exists()


def test_safe_extraction_strip_prefix_and_path_traversal(tmp_path: Path) -> None:
    bop_bytes = _make_zip_bytes(
        {
            "lm/camera.json": b'{"fx": 572.4}',
            "lm/dataset_info.md": b"LineMOD",
        }
    )
    bop_zip = tmp_path / "lm_base.zip"
    bop_zip.write_bytes(bop_bytes)
    bop_split = SplitSpec(
        name="base",
        size_bytes=len(bop_bytes),
        compressed_size_mib=0.01,
        uncompressed_size_mib=0.01,
        checksum_type=None,
        checksum=None,
        extract_mode="zip",
        extract_to=".",
        strip_prefix="lm/",
        extract_root="camera.json",
        default_download=False,
        description="bop strip test",
    )
    bop_dir = tmp_path / "bop_lm"
    extracted = extract_archive(bop_zip, bop_dir, bop_split)
    assert extracted == (bop_dir / "camera.json").resolve()
    assert (bop_dir / "camera.json").is_file()
    assert not (bop_dir / "lm").exists()

    for bad_name in ("../../escape.txt", "dir/file:ads.txt", "dir/CON.txt", "dir/trailing. "):
        evil_zip = tmp_path / "evil.zip"
        evil_zip.write_bytes(_make_zip_bytes({bad_name: b"pwn"}))
        evil_zip_split = SplitSpec(
            name="evil",
            size_bytes=evil_zip.stat().st_size,
            compressed_size_mib=0.01,
            uncompressed_size_mib=0.01,
            checksum_type=None,
            checksum=None,
            extract_mode="zip",
            extract_to=".",
            strip_prefix=None,
            extract_root="evil",
            default_download=False,
            description="evil zip",
        )
        with pytest.raises(PathTraversalError):
            extract_archive(evil_zip, tmp_path / "out_zip", evil_zip_split)

    evil_tar = tmp_path / "evil.tar.gz"
    evil_tar.write_bytes(_make_tar_gz_bytes({"../escape.txt": b"pwn"}))
    evil_tar_split = SplitSpec(
        name="evil_tar",
        size_bytes=evil_tar.stat().st_size,
        compressed_size_mib=0.01,
        uncompressed_size_mib=0.01,
        checksum_type=None,
        checksum=None,
        extract_mode="tar",
        extract_to=".",
        strip_prefix=None,
        extract_root="evil",
        default_download=False,
        description="evil tar",
    )
    with pytest.raises(PathTraversalError):
        extract_archive(evil_tar, tmp_path / "out_tar", evil_tar_split)


def test_confirmation_threshold_and_disk_space_guard(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    registry = load_registry()
    coco = registry.get("coco2017")
    train_split = coco.splits["train2017"]

    downloader = DatasetDownloader(
        registry=registry,
        data_root=tmp_path,
        confirm_threshold_bytes=1024 * 1024 * 1024,
        progress=False,
    )
    with pytest.raises(ConfirmationRequiredError):
        downloader.execute([(coco, [train_split])], yes=False)

    monkeypatch.setattr(
        "shutil.disk_usage",
        lambda _path: type("Usage", (), {"total": 100, "used": 99, "free": 1})(),
    )
    with pytest.raises(InsufficientDiskSpaceError):
        downloader.execute([(coco, [train_split])], yes=True)


def test_manual_multipart_skips_zipfile_extraction(tmp_path: Path) -> None:
    payload = b"not-a-single-zip-volume"
    with _MockFileServer({"/part.z01": payload}) as server:
        split = SplitSpec(
            name="train_real_z01",
            url=f"{server.base_url}/part.z01",
            filename="part.z01",
            multipart_group="train_real",
            size_bytes=len(payload),
            compressed_size_mib=0.001,
            uncompressed_size_mib=0.0,
            checksum_type="sha256",
            checksum=hashlib.sha256(payload).hexdigest(),
            extract_mode="manual_multipart",
            extract_to=".",
            strip_prefix=None,
            extract_root="train_real",
            default_download=False,
            description="multipart test",
        )
        dataset = DatasetSpec(
            id="mock_multi",
            name="Mock Multipart",
            version="1.0",
            homepage="http://example.invalid",
            tasks=("testing",),
            license="MIT",
            license_url="http://example.invalid",
            redistribution_allowed=True,
            annotation_format="mock",
            storage_subdir="mock_multi",
            download_backend="http",
            partial_download_supported=True,
            priority="low",
            citation="Mock",
            splits={"train_real_z01": split},
        )
        downloader = DatasetDownloader(data_root=tmp_path, progress=False)
        res = downloader.execute([(dataset, [split])])
        assert res[0].status == "downloaded_manual_extract"
        assert "7z x " in res[0].message
        assert "-o" in res[0].message
        manifest = load_manifest(tmp_path / "mock_multi")
        assert manifest["splits"]["train_real_z01"]["manual_extraction_required"] is True
        assert manifest["splits"]["train_real_z01"]["extracted"] is False
