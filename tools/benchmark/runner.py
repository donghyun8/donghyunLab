"""Sequential model benchmark runner with VRAM cleanup, CUDA Event timing, FP16 safety, and metrics."""

from __future__ import annotations

import gc
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from PIL import Image

from cvwb.config import load_config
from cvwb.env import already_imported_ml_libs, bootstrap, resolve_device

_BOOTSTRAPPED = False


def _ensure_env(profile: str | None = None) -> None:
    global _BOOTSTRAPPED
    if not _BOOTSTRAPPED and not already_imported_ml_libs():
        bootstrap(profile=profile, create_dirs=True)
        _BOOTSTRAPPED = True
        return
    _BOOTSTRAPPED = True
    load_config(profile=profile, apply_env=True, create_dirs=True)


@dataclass
class BenchmarkRecord:
    """Structured benchmark measurement for one model and precision setting."""

    model_name: str
    task: str
    library: str
    device: str
    requested_precision: str
    effective_precision: str
    status: str
    error_message: str | None = None
    batch_size: int = 1
    input_shape: list[int] = field(default_factory=list)
    warmup_iters: int = 10
    measure_iters: int = 30
    latency_mean_ms: float | None = None
    latency_p50_ms: float | None = None
    latency_p95_ms: float | None = None
    latency_p99_ms: float | None = None
    latency_min_ms: float | None = None
    latency_max_ms: float | None = None
    e2e_mean_ms: float | None = None
    e2e_p50_ms: float | None = None
    e2e_p95_ms: float | None = None
    e2e_p99_ms: float | None = None
    memory_format: str | None = None
    fps: float | None = None
    peak_vram_mb: float | None = None
    param_count_m: float | None = None
    metrics: dict[str, float] = field(default_factory=dict)
    hardware_name: str = "cpu"
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    def to_dict(self) -> dict[str, Any]:
        """Serialize record into a JSON-compatible dictionary."""
        return asdict(self)


def cleanup_model_memory(adapter_or_model: Any | None = None, device: str = "cpu") -> None:
    """Unload model, release Python references, and clear CUDA cache and peak memory stats."""
    if adapter_or_model is not None:
        unload_fn = getattr(adapter_or_model, "unload", None)
        if callable(unload_fn):
            unload_fn()
        del adapter_or_model

    gc.collect()
    import torch

    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def collect_environment_metadata(device: str = "auto") -> dict[str, Any]:
    """Collect reproducible Python, PyTorch, CUDA, cuDNN, and GPU hardware metadata."""
    import platform
    import sys

    _ensure_env()
    import torch

    resolved = resolve_device(device)
    try:
        import torchvision

        tv_version = str(torchvision.__version__)
    except Exception:  # noqa: BLE001
        tv_version = "unavailable"

    cuda_avail = bool(torch.cuda.is_available())
    gpu_name: str | None = None
    gpu_vram_mib: int | None = None
    gpu_cc: str | None = None
    if cuda_avail:
        idx = 0
        if ":" in resolved:
            try:
                idx = int(resolved.split(":", 1)[1])
            except ValueError:
                idx = 0
        props = torch.cuda.get_device_properties(idx)
        gpu_name = str(props.name)
        gpu_vram_mib = int(round(props.total_memory / (1024 * 1024)))
        gpu_cc = f"{props.major}.{props.minor}"

    return {
        "python_version": platform.python_version(),
        "python_executable_name": Path(sys.executable).name,
        "os_platform": platform.platform(),
        "cpu_processor": platform.processor() or platform.machine() or "unknown",
        "torch_version": str(torch.__version__),
        "torchvision_version": tv_version,
        "cuda_available": cuda_avail,
        "cuda_runtime_version": str(torch.version.cuda) if torch.version.cuda else None,
        "cudnn_version": int(torch.backends.cudnn.version())
        if torch.backends.cudnn.is_available()
        else None,
        "device_resolved": resolved,
        "gpu_name": gpu_name,
        "gpu_vram_mib": gpu_vram_mib,
        "gpu_compute_capability": gpu_cc,
        "tf32_matmul_enabled": bool(torch.backends.cuda.matmul.allow_tf32) if cuda_avail else False,
        "tf32_cudnn_enabled": bool(torch.backends.cudnn.allow_tf32) if cuda_avail else False,
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


def _detect_hardware_name(device: str) -> str:
    import platform

    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            idx = 0
            if ":" in device:
                try:
                    idx = int(device.split(":", 1)[1])
                except ValueError:
                    idx = 0
            return str(torch.cuda.get_device_name(idx))
    return platform.processor() or platform.machine() or "cpu"


def _output_is_finite(output: Any) -> bool:
    import torch

    if output is None:
        return True
    if isinstance(output, torch.Tensor):
        if output.is_floating_point():
            return bool(torch.isfinite(output).all().item())
        return True
    if isinstance(output, np.ndarray):
        if np.issubdtype(output.dtype, np.floating):
            return bool(np.isfinite(output).all())
        return True
    if isinstance(output, (list, tuple)):
        return all(_output_is_finite(item) for item in output)
    if isinstance(output, Mapping):
        return all(_output_is_finite(v) for v in output.values())
    for attr in ("logits", "probs", "topk_scores", "boxes_xyxy", "scores"):
        if hasattr(output, attr):
            if not _output_is_finite(getattr(output, attr)):
                return False
    return True


def _count_parameters_millions(adapter: Any) -> float | None:
    module = getattr(adapter, "nn_module", None)
    if module is None or not hasattr(module, "parameters"):
        return None
    total = sum(int(p.numel()) for p in module.parameters())
    return round(total / 1e6, 4)


def measure_latency_and_vram(
    fn: Callable[[], Any],
    device: str,
    batch_size: int = 1,
    warmup_iters: int = 10,
    measure_iters: int = 30,
    check_finite: bool = True,
) -> dict[str, float]:
    """Measure warmup + CUDA Event (or CPU perf_counter) latency percentiles, FPS, and Peak VRAM."""
    import torch

    use_cuda = device.startswith("cuda") and torch.cuda.is_available()
    for _ in range(int(warmup_iters)):
        out = fn()
        if check_finite and not _output_is_finite(out):
            raise FloatingPointError("Non-finite (NaN or Inf) values encountered during warmup.")
    if use_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

    latencies_ms: list[float] = []
    e2e_latencies_ms: list[float] = []
    if use_cuda:
        for _ in range(int(measure_iters)):
            start_evt = torch.cuda.Event(enable_timing=True)
            end_evt = torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            start_evt.record()
            out = fn()
            end_evt.record()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            if check_finite and not _output_is_finite(out):
                raise FloatingPointError("Non-finite (NaN or Inf) values encountered during measurement.")
            latencies_ms.append(float(start_evt.elapsed_time(end_evt)))
            e2e_latencies_ms.append((t1 - t0) * 1000.0)
        peak_vram_mb = float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0))
    else:
        for _ in range(int(measure_iters)):
            t0 = time.perf_counter()
            out = fn()
            t1 = time.perf_counter()
            if check_finite and not _output_is_finite(out):
                raise FloatingPointError("Non-finite (NaN or Inf) values encountered during measurement.")
            elapsed = (t1 - t0) * 1000.0
            latencies_ms.append(elapsed)
            e2e_latencies_ms.append(elapsed)
        peak_vram_mb = 0.0

    arr = np.asarray(latencies_ms, dtype=np.float64)
    e2e_arr = np.asarray(e2e_latencies_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "latency_mean_ms": round(mean_ms, 4),
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 4),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 4),
        "latency_p99_ms": round(float(np.percentile(arr, 99)), 4),
        "latency_min_ms": round(float(np.min(arr)), 4),
        "latency_max_ms": round(float(np.max(arr)), 4),
        "e2e_mean_ms": round(float(np.mean(e2e_arr)), 4),
        "e2e_p50_ms": round(float(np.percentile(e2e_arr, 50)), 4),
        "e2e_p95_ms": round(float(np.percentile(e2e_arr, 95)), 4),
        "e2e_p99_ms": round(float(np.percentile(e2e_arr, 99)), 4),
        "warmup_iters": int(warmup_iters),
        "measure_iters": int(measure_iters),
        "fps": round((1000.0 / max(mean_ms, 1e-9)) * int(batch_size), 3),
        "peak_vram_mb": round(peak_vram_mb, 3),
    }


def _build_synthetic_images(input_size: Sequence[int] | None, batch_size: int, seed: int = 42) -> list[Image.Image]:
    if input_size is not None and len(input_size) == 2:
        h, w = int(input_size[0]), int(input_size[1])
    else:
        h, w = 224, 224
    rng = np.random.default_rng(seed)
    images = []
    for _ in range(int(batch_size)):
        arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
        images.append(Image.fromarray(arr, mode="RGB"))
    return images


class SequentialBenchmarkRunner:
    """Benchmarks models strictly one at a time to stay safely within 8 GB VRAM."""

    def __init__(
        self,
        model_loader: Callable[..., Any] | None = None,
        device: str = "auto",
        precisions: Sequence[str] = ("fp32", "fp16"),
        warmup_iters: int = 10,
        measure_iters: int = 30,
        pretrained: bool = True,
        allow_cpu_fp16: bool = False,
        profile: str | None = None,
    ) -> None:
        _ensure_env(profile=profile)
        self.model_loader = model_loader
        self.device = resolve_device(device)
        self.precisions = tuple(p.lower().strip() for p in precisions)
        self.warmup_iters = int(warmup_iters)
        self.measure_iters = int(measure_iters)
        self.pretrained = bool(pretrained)
        self.allow_cpu_fp16 = bool(allow_cpu_fp16)
        self.hardware_name = _detect_hardware_name(self.device)

    def _get_loader(self) -> Callable[..., Any]:
        if self.model_loader is not None:
            return self.model_loader
        from cvwb.models import load_model

        return load_model

    def benchmark_one(
        self,
        model_name: str,
        precision: str = "fp32",
        sample_images: Sequence[Any] | None = None,
        batch_size: int = 1,
        score_threshold: float = 0.25,
        topk: int = 5,
        metrics: Mapping[str, float] | None = None,
    ) -> BenchmarkRecord:
        """Load one model in the requested precision, measure performance, and free VRAM cleanly."""
        req_prec = precision.lower().strip()
        if req_prec == "fp16" and self.device == "cpu" and not self.allow_cpu_fp16:
            return BenchmarkRecord(
                model_name=model_name,
                task="unknown",
                library="unknown",
                device=self.device,
                requested_precision=req_prec,
                effective_precision="none",
                status="skipped",
                error_message="FP16 CUDA autocast benchmark skipped on CPU device.",
                batch_size=int(batch_size),
                warmup_iters=self.warmup_iters,
                measure_iters=self.measure_iters,
                hardware_name=self.hardware_name,
            )

        loader = self._get_loader()
        adapter: Any = None
        spec: Any = None
        try:
            cleanup_model_memory(None, device=self.device)
            adapter = loader(
                model_name,
                device=self.device,
                precision=req_prec,
                pretrained=self.pretrained,
            )
            spec = getattr(adapter, "spec", None)
            task = str(getattr(spec, "task", "unknown"))
            library = str(getattr(spec, "library", "unknown"))
            input_size = getattr(spec, "input_size", None)
            eff_prec = str(getattr(adapter, "precision", req_prec))

            images = (
                list(sample_images[: int(batch_size)])
                if sample_images is not None
                else _build_synthetic_images(input_size, batch_size=batch_size)
            )
            if images and hasattr(images[0], "size"):
                w, h = images[0].size
                input_shape = [len(images), 3, int(h), int(w)]
            elif images:
                arr = np.asarray(images[0])
                input_shape = [len(images), *list(arr.shape)]
            else:
                input_shape = [int(batch_size), 3, 224, 224]

            def _run_once() -> Any:
                return adapter.predict(images, score_threshold=score_threshold, topk=topk)

            timing = measure_latency_and_vram(
                _run_once,
                device=self.device,
                batch_size=len(images),
                warmup_iters=self.warmup_iters,
                measure_iters=self.measure_iters,
                check_finite=True,
            )
            param_m = _count_parameters_millions(adapter)

            return BenchmarkRecord(
                model_name=model_name,
                task=task,
                library=library,
                device=self.device,
                requested_precision=req_prec,
                effective_precision=eff_prec,
                status="ok",
                error_message=None,
                batch_size=len(images),
                input_shape=input_shape,
                warmup_iters=self.warmup_iters,
                measure_iters=self.measure_iters,
                latency_mean_ms=timing["latency_mean_ms"],
                latency_p50_ms=timing["latency_p50_ms"],
                latency_p95_ms=timing["latency_p95_ms"],
                latency_p99_ms=timing["latency_p99_ms"],
                latency_min_ms=timing["latency_min_ms"],
                latency_max_ms=timing["latency_max_ms"],
                e2e_mean_ms=timing["e2e_mean_ms"],
                e2e_p50_ms=timing["e2e_p50_ms"],
                e2e_p95_ms=timing["e2e_p95_ms"],
                e2e_p99_ms=timing["e2e_p99_ms"],
                fps=timing["fps"],
                peak_vram_mb=timing["peak_vram_mb"],
                param_count_m=param_m,
                metrics={str(k): float(v) for k, v in (metrics or {}).items()},
                hardware_name=self.hardware_name,
            )
        except Exception as exc:  # noqa: BLE001
            status = "fp16_failed" if req_prec == "fp16" else "error"
            return BenchmarkRecord(
                model_name=model_name,
                task=str(getattr(spec, "task", "unknown")),
                library=str(getattr(spec, "library", "unknown")),
                device=self.device,
                requested_precision=req_prec,
                effective_precision="failed",
                status=status,
                error_message=f"{type(exc).__name__}: {exc}",
                batch_size=int(batch_size),
                warmup_iters=self.warmup_iters,
                measure_iters=self.measure_iters,
                hardware_name=self.hardware_name,
            )
        finally:
            cleanup_model_memory(adapter, device=self.device)

    def run(
        self,
        model_names: Sequence[str],
        sample_images: Sequence[Any] | None = None,
        batch_size: int = 1,
        score_threshold: float = 0.25,
        topk: int = 5,
        metrics_by_model: Mapping[str, Mapping[str, float]] | None = None,
    ) -> list[BenchmarkRecord]:
        """Sequentially benchmark every requested model across configured precisions."""
        records: list[BenchmarkRecord] = []
        for model_name in model_names:
            for precision in self.precisions:
                rec = self.benchmark_one(
                    model_name=model_name,
                    precision=precision,
                    sample_images=sample_images,
                    batch_size=batch_size,
                    score_threshold=score_threshold,
                    topk=topk,
                    metrics=(metrics_by_model or {}).get(model_name),
                )
                records.append(rec)
        return records


def compute_classification_accuracy(
    topk_predictions: Sequence[Sequence[int]],
    ground_truth_labels: Sequence[int],
    topk: Sequence[int] = (1, 5),
) -> dict[str, float]:
    """Compute top-k classification accuracies from predicted class index lists."""
    if len(topk_predictions) != len(ground_truth_labels):
        raise ValueError("topk_predictions and ground_truth_labels must have equal length.")
    total = len(ground_truth_labels)
    if total == 0:
        return {f"top{k}_acc": 0.0 for k in topk}

    results: dict[str, float] = {}
    for k in topk:
        hits = 0
        for preds, gt in zip(topk_predictions, ground_truth_labels):
            if int(gt) in [int(p) for p in preds[: int(k)]]:
                hits += 1
        results[f"top{k}_acc"] = round(hits / float(total), 6)
    return results


def _pairwise_iou(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    xa1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    ya1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    xa2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    ya2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter = np.maximum(0.0, xa2 - xa1) * np.maximum(0.0, ya2 - ya1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 1e-12, inter / union, 0.0).astype(np.float32)


def _compute_ap_101(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    recall_points = np.linspace(0.0, 1.0, 101)
    ap_vals = [float(mpre[np.searchsorted(mrec, r, side="left")]) for r in recall_points]
    return float(np.mean(ap_vals))


def _extract_map_entries(
    item: Any,
    require_scores: bool,
) -> tuple[np.ndarray, np.ndarray, list[int], list[str] | None]:
    if isinstance(item, Mapping):
        raw_boxes = item.get("boxes_xyxy", np.zeros((0, 4)))
        raw_scores = item.get("scores", np.ones((0,)))
        raw_labels = item.get("labels", np.zeros((0,)))
        raw_names = item.get("label_names")
    else:
        raw_boxes = getattr(item, "boxes_xyxy", np.zeros((0, 4)))
        raw_scores = getattr(item, "scores", np.ones((0,)))
        raw_labels = getattr(item, "labels", np.zeros((0,)))
        raw_names = getattr(item, "label_names", None)

    if hasattr(raw_boxes, "detach"):
        raw_boxes = raw_boxes.detach().cpu().numpy()
    if hasattr(raw_scores, "detach"):
        raw_scores = raw_scores.detach().cpu().numpy()
    if hasattr(raw_labels, "detach"):
        raw_labels = raw_labels.detach().cpu().numpy()

    boxes = np.asarray(raw_boxes, dtype=np.float32).reshape(-1, 4)
    if require_scores:
        scores = np.asarray(raw_scores, dtype=np.float32).reshape(-1)
        if len(scores) == 0 and len(boxes) > 0:
            scores = np.ones((len(boxes),), dtype=np.float32)
    else:
        scores = np.ones((len(boxes),), dtype=np.float32)

    labels_arr = np.asarray(raw_labels).reshape(-1)
    labels = [int(v) for v in labels_arr.tolist()] if len(labels_arr) > 0 else []
    names: list[str] | None = None
    if raw_names is not None:
        names = [str(v).strip().lower() for v in raw_names]
    return boxes, scores, labels, names


def compute_detection_map(
    predictions: Sequence[Any],
    ground_truths: Sequence[Any],
    iou_thresholds: Sequence[float] = (0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95),
    match_by: str = "auto",
) -> dict[str, float]:
    """Compute COCO-style 101-point interpolated mAP across one or more IoU thresholds.

    Accepts both mapping dicts and ``DetectionOutput`` objects. When ``match_by="auto"``,
    matches classes by normalized ``label_names`` whenever both predictions and ground truths
    supply them, preventing integer ID mismatches across YOLO (0..79) and COCO (1..90).
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have equal length.")

    mode = match_by.lower().strip()
    if mode not in ("auto", "label_names", "labels"):
        raise ValueError(f"Unsupported match_by={match_by!r}; expected 'auto', 'label_names', or 'labels'.")

    parsed_preds = [_extract_map_entries(p, require_scores=True) for p in predictions]
    parsed_gts = [_extract_map_entries(g, require_scores=False) for g in ground_truths]

    if mode == "auto":
        gt_has_names = any(names is not None and len(names) > 0 for _, _, _, names in parsed_gts)
        pred_has_names = any(names is not None and len(names) > 0 for _, _, _, names in parsed_preds)
        use_names = gt_has_names and pred_has_names
    else:
        use_names = mode == "label_names"

    classes: set[str] = set()
    gt_by_class_img: dict[tuple[str, int], np.ndarray] = {}
    gt_count_by_class: dict[str, int] = {}

    for img_idx, (boxes, _scores, labels, names) in enumerate(parsed_gts):
        if len(boxes) == 0:
            continue
        keys = names if (use_names and names is not None and len(names) == len(boxes)) else [str(v) for v in labels]
        unique_keys = sorted(set(keys))
        for cls_key in unique_keys:
            classes.add(cls_key)
            mask = np.array([k == cls_key for k in keys], dtype=bool)
            cls_boxes = boxes[mask]
            gt_by_class_img[(cls_key, img_idx)] = cls_boxes
            gt_count_by_class[cls_key] = gt_count_by_class.get(cls_key, 0) + len(cls_boxes)

    preds_by_class: dict[str, list[tuple[int, float, np.ndarray]]] = {}
    for img_idx, (boxes, scores, labels, names) in enumerate(parsed_preds):
        if len(boxes) == 0:
            continue
        keys = names if (use_names and names is not None and len(names) == len(boxes)) else [str(v) for v in labels]
        for b, s, cls_key in zip(boxes, scores, keys):
            preds_by_class.setdefault(cls_key, []).append((img_idx, float(s), b))

    if not classes:
        return {"map": 0.0, "map50": 0.0}

    map_per_thr: dict[float, float] = {}
    for thr in iou_thresholds:
        aps: list[float] = []
        for cls_key in sorted(classes):
            num_gt = gt_count_by_class.get(cls_key, 0)
            if num_gt == 0:
                continue
            cls_preds = sorted(preds_by_class.get(cls_key, []), key=lambda item: -item[1])
            if not cls_preds:
                aps.append(0.0)
                continue

            matched_flags: dict[int, np.ndarray] = {
                img_idx: np.zeros((len(boxes),), dtype=bool)
                for (c, img_idx), boxes in gt_by_class_img.items()
                if c == cls_key
            }
            tp = np.zeros((len(cls_preds),), dtype=np.float64)
            fp = np.zeros((len(cls_preds),), dtype=np.float64)

            for p_idx, (img_idx, _score, box) in enumerate(cls_preds):
                gt_boxes = gt_by_class_img.get((cls_key, img_idx))
                if gt_boxes is None or len(gt_boxes) == 0:
                    fp[p_idx] = 1.0
                    continue
                ious = _pairwise_iou(box[None, :], gt_boxes)[0]
                best_gt = int(np.argmax(ious))
                if float(ious[best_gt]) >= float(thr) and not matched_flags[img_idx][best_gt]:
                    tp[p_idx] = 1.0
                    matched_flags[img_idx][best_gt] = True
                else:
                    fp[p_idx] = 1.0

            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            recalls = cum_tp / float(num_gt)
            precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)
            aps.append(_compute_ap_101(recalls, precisions))

        map_per_thr[float(thr)] = float(np.mean(aps)) if aps else 0.0

    summary: dict[str, float] = {
        "map": round(float(np.mean(list(map_per_thr.values()))), 6),
    }
    if 0.5 in map_per_thr:
        summary["map50"] = round(map_per_thr[0.5], 6)
    if 0.75 in map_per_thr:
        summary["map75"] = round(map_per_thr[0.75], 6)
    return summary


def _extract_detection_fields(pred: Any) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if isinstance(pred, Mapping):
        boxes = np.asarray(pred.get("boxes_xyxy", np.zeros((0, 4))), dtype=np.float32).reshape(-1, 4)
        scores = np.asarray(pred.get("scores", np.zeros((0,))), dtype=np.float32).reshape(-1)
        labels = [str(v) for v in (pred.get("label_names") or pred.get("labels") or [])]
        return boxes, scores, labels

    boxes_raw = getattr(pred, "boxes_xyxy", np.zeros((0, 4)))
    scores_raw = getattr(pred, "scores", np.zeros((0,)))
    if hasattr(boxes_raw, "detach"):
        boxes_raw = boxes_raw.detach().cpu().numpy()
    if hasattr(scores_raw, "detach"):
        scores_raw = scores_raw.detach().cpu().numpy()
    boxes = np.asarray(boxes_raw, dtype=np.float32).reshape(-1, 4)
    scores = np.asarray(scores_raw, dtype=np.float32).reshape(-1)
    lbls = getattr(pred, "label_names", None)
    if lbls is None or len(lbls) == 0:
        raw_lbls = getattr(pred, "labels", [])
        if hasattr(raw_lbls, "detach"):
            raw_lbls = raw_lbls.detach().cpu().numpy()
        lbls = [str(int(v)) for v in np.asarray(raw_lbls).reshape(-1)]
    return boxes, scores, [str(v) for v in lbls]


def _format_classification_label(pred: Any) -> str:
    if isinstance(pred, Mapping):
        lbl = pred.get("label", pred.get("topk_labels", ["?"])[0])
        score = float(pred.get("score", pred.get("confidence", 0.0)))
        return f"{lbl} ({score:.2f})"
    if isinstance(pred, str):
        return pred
    topk_labels = getattr(pred, "topk_labels", None)
    topk_scores = getattr(pred, "topk_scores", None)
    if topk_labels is not None and len(topk_labels) > 0:
        lbl = topk_labels[0]
        if isinstance(lbl, (list, tuple)):
            lbl = lbl[0]
    else:
        idx = getattr(pred, "topk_indices", [0])
        if hasattr(idx, "detach"):
            idx = idx.detach().cpu().numpy()
        lbl = str(int(np.asarray(idx).reshape(-1)[0]))
    if topk_scores is not None:
        if hasattr(topk_scores, "detach"):
            topk_scores = topk_scores.detach().cpu().numpy()
        score = float(np.asarray(topk_scores).reshape(-1)[0])
        return f"{lbl} ({score:.2f})"
    return str(lbl)


def render_qualitative_comparison_grid(
    images_rgb: Sequence[Any],
    model_predictions: Mapping[str, Sequence[Any]],
    task: str = "classification",
    ground_truths: Sequence[Any] | None = None,
    score_threshold: float = 0.25,
    title: str = "Multi-Model Qualitative Comparison",
    save_path: Path | str | None = None,
) -> Any:
    """Render side-by-side predictions from multiple models on identical samples."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Rectangle

    num_samples = len(images_rgb)
    model_names = list(model_predictions.keys())
    if num_samples == 0 or not model_names:
        raise ValueError("images_rgb and model_predictions must be non-empty.")

    has_gt = ground_truths is not None
    ncols = len(model_names) + (1 if has_gt else 0)
    fig = Figure(figsize=(ncols * 3.6, num_samples * 3.2 + 0.8), dpi=120)
    FigureCanvasAgg(fig)

    col_headers = (["Ground Truth"] if has_gt else []) + model_names
    for row_idx in range(num_samples):
        rgb = np.asarray(images_rgb[row_idx])
        if rgb.dtype != np.uint8:
            rgb_f = rgb.astype(np.float32)
            if rgb_f.max() <= 1.0:
                rgb_f *= 255.0
            rgb = np.clip(rgb_f, 0.0, 255.0).astype(np.uint8)

        col_items: list[tuple[str, Any, bool]] = []
        if has_gt:
            col_items.append(("Ground Truth", ground_truths[row_idx], True))
        for mname in model_names:
            col_items.append((mname, model_predictions[mname][row_idx], False))

        for col_idx, (col_name, item, is_gt) in enumerate(col_items):
            ax = fig.add_subplot(num_samples, ncols, row_idx * ncols + col_idx + 1)
            ax.imshow(rgb)
            ax.set_xticks([])
            ax.set_yticks([])

            if task.lower() == "detection":
                boxes, scores, labels = _extract_detection_fields(item)
                edge_color = "#38bdf8" if is_gt else "#22c55e"
                bg_color = "#0369a1" if is_gt else "#15803d"
                drawn = 0
                for b_idx in range(len(boxes)):
                    sc = float(scores[b_idx]) if b_idx < len(scores) else 1.0
                    if not is_gt and sc < float(score_threshold):
                        continue
                    x1, y1, x2, y2 = boxes[b_idx]
                    rect = Rectangle(
                        (x1, y1),
                        max(x2 - x1, 1.0),
                        max(y2 - y1, 1.0),
                        linewidth=1.5,
                        edgecolor=edge_color,
                        facecolor="none",
                    )
                    ax.add_patch(rect)
                    lbl = labels[b_idx] if b_idx < len(labels) else "obj"
                    tag = lbl if is_gt else f"{lbl} {sc:.2f}"
                    ax.text(
                        x1,
                        max(y1 - 3.0, 2.0),
                        tag,
                        fontsize=6.5,
                        color="white",
                        bbox={"facecolor": bg_color, "alpha": 0.75, "pad": 1.0, "edgecolor": "none"},
                    )
                    drawn += 1
                subtitle = f"{col_headers[col_idx]} (n={drawn})" if row_idx == 0 else f"n={drawn}"
                ax.set_title(subtitle, fontsize=8.5)
            else:
                pred_text = _format_classification_label(item)
                header = f"{col_headers[col_idx]}\n{pred_text}" if row_idx == 0 else pred_text
                ax.set_title(header, fontsize=8.5)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    if save_path is not None:
        out = Path(save_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig
