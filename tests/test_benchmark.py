"""Unit tests for sequential benchmark runner, FP16 failure logging, metrics, and reporting."""

from __future__ import annotations

import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for candidate in (str(REPO_ROOT), str(SRC_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)


@dataclass
class _MockSpec:
    name: str
    task: str
    library: str
    input_size: tuple[int, int] = (32, 32)
    fp16_verified: bool = True


class _MockAdapter:
    active_count: int = 0
    max_concurrent: int = 0
    unload_calls: list[str] = []

    def __init__(self, name: str, device: str, precision: str, fail_fp16: bool = False, nan_fp16: bool = False) -> None:
        import torch.nn as nn

        self.spec = _MockSpec(name=name, task="classification", library="mock")
        self.device = device
        self.precision = precision
        self._fail_fp16 = fail_fp16
        self._nan_fp16 = nan_fp16
        self.nn_module = nn.Linear(8, 4)

        type(self).active_count += 1
        type(self).max_concurrent = max(type(self).max_concurrent, type(self).active_count)

    def predict(self, images: list[Any], score_threshold: float = 0.25, topk: int = 5) -> dict[str, Any]:
        if self.precision == "fp16" and self._fail_fp16:
            raise RuntimeError("Simulated FP16 kernel error")
        if self.precision == "fp16" and self._nan_fp16:
            return {"logits": np.array([[float("nan"), 1.0]], dtype=np.float32)}
        return {"logits": np.array([[0.2, 0.8]], dtype=np.float32)}

    def unload(self) -> None:
        type(self).active_count = max(0, type(self).active_count - 1)
        type(self).unload_calls.append(f"{self.spec.name}:{self.precision}")


def test_sequential_benchmark_runner_lifecycle_and_fp16_failure_recording() -> None:
    from tools.benchmark.runner import SequentialBenchmarkRunner

    _MockAdapter.active_count = 0
    _MockAdapter.max_concurrent = 0
    _MockAdapter.unload_calls = []

    def _loader(name: str, device: str, precision: str, pretrained: bool) -> _MockAdapter:
        return _MockAdapter(
            name=name,
            device=device,
            precision=precision,
            fail_fp16=(name == "model_err_fp16"),
            nan_fp16=(name == "model_nan_fp16"),
        )

    runner = SequentialBenchmarkRunner(
        model_loader=_loader,
        device="cpu",
        precisions=("fp32", "fp16"),
        warmup_iters=2,
        measure_iters=5,
        pretrained=False,
        allow_cpu_fp16=True,
    )
    records = runner.run(["model_ok", "model_err_fp16", "model_nan_fp16"], batch_size=1)

    assert len(records) == 6
    assert _MockAdapter.max_concurrent == 1
    assert _MockAdapter.active_count == 0
    assert len(_MockAdapter.unload_calls) == 6

    by_key = {(r.model_name, r.requested_precision): r for r in records}
    ok_fp32 = by_key[("model_ok", "fp32")]
    assert ok_fp32.status == "ok"
    assert ok_fp32.latency_mean_ms is not None and ok_fp32.latency_mean_ms > 0.0
    assert ok_fp32.latency_p95_ms is not None and ok_fp32.latency_p95_ms >= ok_fp32.latency_p50_ms
    assert ok_fp32.fps is not None and ok_fp32.fps > 0.0

    err_fp16 = by_key[("model_err_fp16", "fp16")]
    assert err_fp16.status == "fp16_failed"
    assert "RuntimeError" in (err_fp16.error_message or "")

    nan_fp16 = by_key[("model_nan_fp16", "fp16")]
    assert nan_fp16.status == "fp16_failed"
    assert "FloatingPointError" in (nan_fp16.error_message or "")


def test_cpu_skips_fp16_by_default() -> None:
    from tools.benchmark.runner import SequentialBenchmarkRunner

    runner = SequentialBenchmarkRunner(
        model_loader=lambda name, device, precision, pretrained: _MockAdapter(name, device, precision),
        device="cpu",
        precisions=("fp32", "fp16"),
        warmup_iters=1,
        measure_iters=2,
        pretrained=False,
        allow_cpu_fp16=False,
    )
    records = runner.run(["model_ok"])
    assert records[0].status == "ok"
    assert records[1].status == "skipped"


def test_classification_accuracy_and_detection_map_metrics() -> None:
    from tools.benchmark.runner import compute_classification_accuracy, compute_detection_map

    acc = compute_classification_accuracy(
        topk_predictions=[[1, 2, 3], [0, 4, 5], [2, 3, 1], [3, 0, 1]],
        ground_truth_labels=[1, 4, 9, 3],
        topk=(1, 3),
    )
    assert acc["top1_acc"] == pytest.approx(0.5)
    assert acc["top3_acc"] == pytest.approx(0.75)

    gts = [
        {"boxes_xyxy": [[10, 10, 50, 50], [60, 60, 90, 90]], "labels": [1, 2]},
        {"boxes_xyxy": [[5, 5, 25, 25]], "labels": [1]},
    ]
    perfect_preds = [
        {"boxes_xyxy": [[10, 10, 50, 50], [60, 60, 90, 90]], "scores": [0.95, 0.90], "labels": [1, 2]},
        {"boxes_xyxy": [[5, 5, 25, 25]], "scores": [0.88], "labels": [1]},
    ]
    perfect_map = compute_detection_map(perfect_preds, gts)
    assert perfect_map["map50"] == pytest.approx(1.0)
    assert perfect_map["map"] == pytest.approx(1.0)

    noisy_preds = [
        {
            "boxes_xyxy": [[10, 10, 50, 50], [0, 0, 10, 10]],
            "scores": [0.80, 0.99],
            "labels": [1, 1],
        },
        {"boxes_xyxy": [[5, 5, 25, 25]], "scores": [0.90], "labels": [1]},
    ]
    noisy_map = compute_detection_map(noisy_preds, gts, iou_thresholds=(0.5,))
    assert 0.0 < noisy_map["map50"] < 0.75


def test_qualitative_grid_and_report_serialization_and_plots(tmp_path: Path) -> None:
    from tools.benchmark.report import (
        load_benchmark_report,
        plot_benchmark_summary,
        save_benchmark_report,
    )
    from tools.benchmark.runner import BenchmarkRecord, render_qualitative_comparison_grid

    images = [
        np.full((64, 64, 3), 80, dtype=np.uint8),
        np.full((64, 64, 3), 160, dtype=np.uint8),
    ]
    cls_png = tmp_path / "cls_grid.png"
    cls_fig = render_qualitative_comparison_grid(
        images_rgb=images,
        model_predictions={
            "resnet18": [{"label": "cat", "score": 0.91}, {"label": "dog", "score": 0.87}],
            "vit_b16": [{"label": "cat", "score": 0.95}, {"label": "dog", "score": 0.82}],
        },
        task="classification",
        ground_truths=["cat", "dog"],
        save_path=cls_png,
    )
    assert cls_fig is not None and cls_png.is_file()

    det_png = tmp_path / "det_grid.png"
    det_fig = render_qualitative_comparison_grid(
        images_rgb=images,
        model_predictions={
            "yolo11n": [
                {"boxes_xyxy": [[5, 5, 30, 30]], "scores": [0.9], "label_names": ["person"]},
                {"boxes_xyxy": [[10, 10, 40, 40]], "scores": [0.8], "label_names": ["car"]},
            ],
        },
        task="detection",
        ground_truths=[
            {"boxes_xyxy": [[6, 6, 29, 29]], "label_names": ["person"]},
            {"boxes_xyxy": [[11, 11, 41, 41]], "label_names": ["car"]},
        ],
        save_path=det_png,
    )
    assert det_fig is not None and det_png.is_file()

    records = [
        BenchmarkRecord(
            model_name="resnet18",
            task="classification",
            library="torchvision",
            device="cuda",
            requested_precision="fp32",
            effective_precision="fp32",
            status="ok",
            latency_mean_ms=2.4,
            latency_p50_ms=2.3,
            latency_p95_ms=2.9,
            fps=416.7,
            peak_vram_mb=120.5,
            metrics={"top1_acc": 0.697},
        ),
        BenchmarkRecord(
            model_name="resnet18",
            task="classification",
            library="torchvision",
            device="cuda",
            requested_precision="fp16",
            effective_precision="fp16",
            status="ok",
            latency_mean_ms=1.5,
            latency_p50_ms=1.4,
            latency_p95_ms=1.8,
            fps=666.7,
            peak_vram_mb=85.2,
            metrics={"top1_acc": 0.696},
        ),
        BenchmarkRecord(
            model_name="detr_resnet50",
            task="detection",
            library="huggingface",
            device="cuda",
            requested_precision="fp16",
            effective_precision="failed",
            status="fp16_failed",
            error_message="FloatingPointError: NaN output under FP16 autocast",
        ),
    ]

    paths = save_benchmark_report(records, run_name="smoke_bench", runs_root=tmp_path / "runs")
    assert paths["json"].is_file()
    assert paths["csv"].is_file()

    reloaded = load_benchmark_report(paths["json"])
    assert len(reloaded) == 3
    assert reloaded[2]["status"] == "fp16_failed"

    with paths["csv"].open("r", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == 3
    assert "metric_top1_acc" in csv_rows[0]

    plot_png = tmp_path / "bench_summary.png"
    fig = plot_benchmark_summary(records, save_path=plot_png)
    assert fig is not None and plot_png.is_file()


def test_runner_integration_with_real_model_zoo_adapter() -> None:
    from tools.benchmark.runner import SequentialBenchmarkRunner

    runner = SequentialBenchmarkRunner(
        device="cpu",
        precisions=("fp32",),
        warmup_iters=1,
        measure_iters=2,
        pretrained=False,
    )
    records = runner.run(["resnet18"], batch_size=1)
    assert len(records) == 1
    rec = records[0]
    assert rec.status == "ok"
    assert rec.task == "classification"
    assert rec.library == "torchvision"
    assert rec.param_count_m is not None and rec.param_count_m > 10.0
    assert rec.latency_mean_ms is not None and rec.latency_mean_ms > 0.0


def test_compute_detection_map_cross_detector_label_names_and_detection_output() -> None:
    import torch

    from cvwb.models.adapters import DetectionOutput
    from tools.benchmark.runner import compute_detection_map

    coco_gts = [
        {
            "boxes_xyxy": [[10.0, 10.0, 50.0, 50.0], [60.0, 60.0, 90.0, 90.0]],
            "labels": [1, 3],
            "label_names": ["person", "car"],
        }
    ]
    yolo_preds = [
        DetectionOutput(
            boxes_xyxy=torch.tensor([[10.0, 10.0, 50.0, 50.0], [60.0, 60.0, 90.0, 90.0]]),
            scores=torch.tensor([0.95, 0.88]),
            labels=torch.tensor([0, 2]),
            label_names=["Person", "CAR"],
        )
    ]

    result = compute_detection_map(yolo_preds, coco_gts)
    assert result["map50"] == pytest.approx(1.0)
    assert result["map"] == pytest.approx(1.0)

    id_only = compute_detection_map(yolo_preds, coco_gts, match_by="labels")
    assert id_only["map50"] == pytest.approx(0.0)


def test_plot_benchmark_summary_disambiguates_multiple_batch_sizes(tmp_path: Path) -> None:
    from tools.benchmark.report import plot_benchmark_summary
    from tools.benchmark.runner import BenchmarkRecord

    records = [
        BenchmarkRecord(
            model_name="resnet18",
            task="classification",
            library="torchvision",
            device="cuda",
            requested_precision="fp32",
            effective_precision="fp32",
            status="ok",
            batch_size=1,
            latency_mean_ms=2.0,
            latency_p95_ms=2.3,
            fps=500.0,
            peak_vram_mb=100.0,
        ),
        BenchmarkRecord(
            model_name="resnet18",
            task="classification",
            library="torchvision",
            device="cuda",
            requested_precision="fp32",
            effective_precision="fp32",
            status="ok",
            batch_size=4,
            latency_mean_ms=5.0,
            latency_p95_ms=5.5,
            fps=800.0,
            peak_vram_mb=180.0,
        ),
    ]
    out_png = tmp_path / "bs_summary.png"
    fig = plot_benchmark_summary(records, save_path=out_png)
    tick_labels = [t.get_text() for t in fig.axes[0].get_xticklabels()]
    assert "resnet18 (bs=1)" in tick_labels
    assert "resnet18 (bs=4)" in tick_labels
    assert out_png.is_file()


def test_p99_e2e_metrics_and_environment_metadata(tmp_path: Path) -> None:
    from tools.benchmark import (
        BenchmarkRecord,
        collect_environment_metadata,
        measure_latency_and_vram,
        save_benchmark_report,
    )

    timing = measure_latency_and_vram(
        lambda: np.ones((16, 16), dtype=np.float32) * 2.0,
        device="cpu",
        batch_size=1,
        warmup_iters=2,
        measure_iters=10,
    )
    assert timing["warmup_iters"] == 2
    assert timing["measure_iters"] == 10
    assert timing["latency_p50_ms"] <= timing["latency_p95_ms"] <= timing["latency_p99_ms"]
    assert timing["e2e_p50_ms"] <= timing["e2e_p95_ms"] <= timing["e2e_p99_ms"]
    assert timing["e2e_mean_ms"] == pytest.approx(timing["latency_mean_ms"])

    meta = collect_environment_metadata(device="cpu")
    assert meta["device_resolved"] == "cpu"
    assert meta["torch_version"]
    assert "tf32_matmul_enabled" in meta
    assert "cudnn_version" in meta

    rec = BenchmarkRecord(
        model_name="resnet18",
        task="classification",
        library="torchvision",
        device="cpu",
        requested_precision="fp32",
        effective_precision="fp32",
        status="ok",
        latency_mean_ms=timing["latency_mean_ms"],
        latency_p50_ms=timing["latency_p50_ms"],
        latency_p95_ms=timing["latency_p95_ms"],
        latency_p99_ms=timing["latency_p99_ms"],
        e2e_mean_ms=timing["e2e_mean_ms"],
        e2e_p50_ms=timing["e2e_p50_ms"],
        e2e_p95_ms=timing["e2e_p95_ms"],
        e2e_p99_ms=timing["e2e_p99_ms"],
        memory_format="channels_last",
    )
    paths = save_benchmark_report([rec], run_name="p99_test", runs_root=tmp_path / "runs")
    with paths["csv"].open("r", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["memory_format"] == "channels_last"
    assert float(rows[0]["latency_p99_ms"]) == pytest.approx(timing["latency_p99_ms"])
    assert float(rows[0]["e2e_p99_ms"]) == pytest.approx(timing["e2e_p99_ms"])
