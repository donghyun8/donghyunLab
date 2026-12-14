"""Unified model adapters, shared output contracts, and lazy-loading factory."""

from __future__ import annotations

import contextlib
import gc
import os
import sys
import warnings
from abc import ABC, abstractmethod
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from cvwb.config import load_config
from cvwb.env import bootstrap, resolve_device
from cvwb.models.registry import ModelSpec, load_model_registry

VALID_PRECISIONS: frozenset[str] = frozenset({"fp32", "fp16"})
_BOOTSTRAPPED_ROOTS: set[Path] = set()


class FP16InferenceError(RuntimeError):
    """Raised when FP16 inference fails or produces non-finite outputs."""


@dataclass
class ClassificationOutput:
    """Standardized output contract for image classification adapters."""

    logits: Any
    probs: Any
    topk_indices: Any
    topk_scores: Any
    topk_labels: list[list[str]]


@dataclass
class DetectionOutput:
    """Standardized per-image output contract for object detection adapters."""

    boxes_xyxy: Any
    scores: Any
    labels: Any
    label_names: list[str]
    raw_outputs: Any = None


def _sync_hub_cache_after_import(weight_dir: Path) -> None:
    """Ensure already-imported torch and huggingface_hub modules point at weight_dir."""
    weight_dir_str = str(weight_dir)
    if "torch" in sys.modules:
        import torch

        torch.hub.set_dir(weight_dir_str)
    hf_const = sys.modules.get("huggingface_hub.constants")
    if hf_const is not None and hasattr(hf_const, "HF_HUB_CACHE"):
        hf_const.HF_HUB_CACHE = weight_dir_str


@contextlib.contextmanager
def _scoped_hub_cache(weight_dir: Path) -> Iterator[None]:
    """Direct hub weight downloads strictly into weight_dir, restoring global state on exit."""
    weight_dir.mkdir(parents=True, exist_ok=True)
    weight_dir_str = str(weight_dir)

    prev_env = {
        key: os.environ.get(key)
        for key in ("TORCH_HOME", "TIMM_CACHE_DIR", "HF_HUB_CACHE")
    }
    prev_torch_dir: str | None = None
    if "torch" in sys.modules:
        import torch

        prev_torch_dir = torch.hub.get_dir()
        torch.hub.set_dir(weight_dir_str)

    hf_const_before = sys.modules.get("huggingface_hub.constants")
    prev_hf_const: str | None = None
    if hf_const_before is not None and hasattr(hf_const_before, "HF_HUB_CACHE"):
        prev_hf_const = str(hf_const_before.HF_HUB_CACHE)
        hf_const_before.HF_HUB_CACHE = weight_dir_str

    os.environ["TORCH_HOME"] = weight_dir_str
    os.environ["TIMM_CACHE_DIR"] = weight_dir_str
    os.environ["HF_HUB_CACHE"] = weight_dir_str

    try:
        yield
    finally:
        for key, value in prev_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value

        hf_const_after = sys.modules.get("huggingface_hub.constants")
        if hf_const_after is not None and hasattr(hf_const_after, "HF_HUB_CACHE"):
            restore_hf = prev_hf_const or prev_env["HF_HUB_CACHE"]
            if restore_hf is not None:
                hf_const_after.HF_HUB_CACHE = restore_hf

        if "torch" in sys.modules:
            import torch

            restore_torch = prev_torch_dir or prev_env["TORCH_HOME"]
            if restore_torch is not None:
                torch.hub.set_dir(restore_torch)


def _is_batch_input(images: Any) -> bool:
    """Return True when images represents an explicit batch rather than a single image."""
    if isinstance(images, (list, tuple)):
        return True
    if hasattr(images, "ndim") and not isinstance(images, (str, bytes, Path)):
        return int(images.ndim) == 4
    return False


def _single_item_to_rgb_tensor(item: Any, *, already_normalized: bool = False) -> Any:
    """Convert one image (PIL, Path, str, ndarray, Tensor) into a float32 (3, H, W) tensor.

    Auto-scales uint8 inputs and float arrays/tensors with pixel ranges > 10.0 by 1/255.0
    unless ``already_normalized=True`` is explicitly set by the caller.
    """
    import numpy as np
    import torch
    from PIL import Image

    if isinstance(item, (str, Path)):
        path = Path(item)
        if not path.is_file():
            raise FileNotFoundError(f"Image file not found: {path}")
        with Image.open(path) as img:
            item = img.convert("RGB")

    if isinstance(item, Image.Image):
        rgb = item.convert("RGB")
        arr = np.asarray(rgb, dtype=np.float32) / 255.0
        return torch.from_numpy(arr).permute(2, 0, 1).contiguous()

    if isinstance(item, np.ndarray):
        arr = item
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.ndim == 3:
            if arr.shape[2] == 1:
                arr = np.repeat(arr, 3, axis=2)
            elif arr.shape[2] == 4:
                arr = arr[:, :, :3]
            elif arr.shape[2] != 3:
                raise ValueError(f"Expected 1, 3, or 4 channels in HWC ndarray, got shape {arr.shape}")
        else:
            raise ValueError(f"Expected 2D or 3D image ndarray, got shape {arr.shape}")

        if arr.dtype == np.uint8:
            arr_f = arr.astype(np.float32) / 255.0
            return torch.from_numpy(arr_f).permute(2, 0, 1).contiguous()

        arr_f = arr.astype(np.float32)
        if not already_normalized and arr_f.size:
            min_val = float(arr_f.min())
            max_val = float(arr_f.max())
            if min_val >= 0.0 and max_val > 10.0:
                arr_f = arr_f / 255.0
        return torch.from_numpy(arr_f).permute(2, 0, 1).contiguous()

    if isinstance(item, torch.Tensor):
        tensor = item.detach()
        if tensor.ndim != 3:
            raise ValueError(f"Expected 3D CHW image tensor, got shape {tuple(tensor.shape)}")
        channels = int(tensor.shape[0])
        if channels == 1:
            tensor = tensor.repeat(3, 1, 1)
        elif channels == 4:
            tensor = tensor[:3]
        elif channels != 3:
            raise ValueError(f"Expected 1, 3, or 4 channels in CHW tensor, got shape {tuple(tensor.shape)}")

        if tensor.dtype == torch.uint8:
            return tensor.to(dtype=torch.float32) / 255.0

        tensor_f = tensor.to(dtype=torch.float32)
        if not already_normalized and tensor_f.numel():
            min_val = float(tensor_f.min().item())
            max_val = float(tensor_f.max().item())
            if min_val >= 0.0 and max_val > 10.0:
                tensor_f = tensor_f / 255.0
        return tensor_f

    raise TypeError(
        f"Unsupported image input type {type(item).__name__}; expected PIL.Image, "
        "numpy.ndarray, torch.Tensor, Path/str, or a sequence of images."
    )


def _resize_short_and_center_crop(
    tensor_chw: Any,
    target_size: tuple[int, int],
    *,
    crop_pct: float = 0.875,
) -> Any:
    """Aspect-preserving short-side resize followed by center crop to target_size (H, W)."""
    import torch.nn.functional as F

    target_h, target_w = int(target_size[0]), int(target_size[1])
    _, height, width = (int(tensor_chw.shape[0]), int(tensor_chw.shape[1]), int(tensor_chw.shape[2]))

    resize_short = max(1, int(round(min(target_h, target_w) / float(crop_pct))))
    short_side = min(height, width)
    scale = max(resize_short / float(short_side), target_h / float(height), target_w / float(width))
    new_h = max(target_h, int(round(height * scale)))
    new_w = max(target_w, int(round(width * scale)))

    if (new_h, new_w) != (height, width):
        tensor_chw = F.interpolate(
            tensor_chw.unsqueeze(0),
            size=(new_h, new_w),
            mode="bilinear",
            align_corners=False,
            antialias=True,
        ).squeeze(0)

    top = max(0, (new_h - target_h) // 2)
    left = max(0, (new_w - target_w) // 2)
    return tensor_chw[:, top : top + target_h, left : left + target_w].contiguous()


def _unpack_image_items(images: Any) -> tuple[list[Any], bool]:
    """Unpack single or batched image inputs into a non-empty list of single items."""
    is_batch = _is_batch_input(images)
    if isinstance(images, (list, tuple)):
        if not images:
            raise ValueError("images sequence must not be empty")
        return list(images), True

    if hasattr(images, "ndim") and not isinstance(images, (str, bytes, Path)):
        if int(images.ndim) == 4:
            if int(images.shape[0]) == 0:
                raise ValueError("images batch dimension must be > 0")
            return [images[i] for i in range(int(images.shape[0]))], True

    return [images], is_batch


def _coerce_to_pil_list(images: Any) -> tuple[list[Any], bool]:
    """Convert single or batched inputs into a list of RGB PIL.Image instances."""
    import numpy as np
    import torch
    from PIL import Image

    raw_items, is_batch = _unpack_image_items(images)
    pil_images: list[Any] = []
    for item in raw_items:
        if isinstance(item, Image.Image):
            pil_images.append(item.convert("RGB"))
        elif isinstance(item, (str, Path)):
            path = Path(item)
            if not path.is_file():
                raise FileNotFoundError(f"Image file not found: {path}")
            with Image.open(path) as img:
                pil_images.append(img.convert("RGB"))
        else:
            tensor_chw = _single_item_to_rgb_tensor(item, already_normalized=False)
            cpu_tensor = tensor_chw.detach().cpu()
            min_v = float(cpu_tensor.min().item()) if cpu_tensor.numel() else 0.0
            max_v = float(cpu_tensor.max().item()) if cpu_tensor.numel() else 0.0
            if min_v < 0.0 or max_v > 1.0:
                span = max_v - min_v
                if span > 1e-6:
                    cpu_tensor = (cpu_tensor - min_v) / span
                else:
                    cpu_tensor = cpu_tensor.clamp(0.0, 1.0)
            arr_u8 = (
                (cpu_tensor.clamp(0.0, 1.0) * 255.0)
                .round()
                .to(dtype=torch.uint8)
                .permute(1, 2, 0)
                .numpy()
            )
            if arr_u8.dtype != np.uint8:
                arr_u8 = arr_u8.astype(np.uint8)
            pil_images.append(Image.fromarray(arr_u8, mode="RGB"))
    return pil_images, is_batch


def _check_finite_under_fp16(tensor: Any, *, model_name: str, tensor_name: str) -> None:
    """Raise FP16InferenceError if tensor contains NaN or Inf values."""
    import torch

    if isinstance(tensor, torch.Tensor) and tensor.numel() > 0:
        if not bool(torch.isfinite(tensor).all().item()):
            raise FP16InferenceError(
                f"Model {model_name!r} produced non-finite values (NaN/Inf) in {tensor_name!r} "
                "under FP16 inference. Run with precision='fp32' for reliable outputs."
            )


def _default_imagenet_categories(num_classes: int) -> list[str]:
    """Return local ImageNet-1K category names when torchvision metadata is available."""
    if num_classes == 1000:
        try:
            import torchvision.models as tv_models

            cats = tv_models.ResNet18_Weights.DEFAULT.meta.get("categories")
            if isinstance(cats, (list, tuple)) and len(cats) == 1000:
                return [str(c) for c in cats]
        except Exception:
            pass
    return [f"class_{idx}" for idx in range(num_classes)]


class BaseModelAdapter(ABC):
    """Common interface implemented by all pretrained model backend adapters."""

    def __init__(
        self,
        spec: ModelSpec,
        *,
        device: str,
        precision: str,
        weight_dir: Path,
        categories: Sequence[str] | None = None,
    ) -> None:
        self._spec = spec
        self._device = device
        self._precision = precision
        self._weight_dir = weight_dir
        self._categories: dict[int, str] = (
            {idx: str(label) for idx, label in enumerate(categories)}
            if categories is not None
            else {}
        )
        self._unloaded = False

    @property
    def spec(self) -> ModelSpec:
        """Registry specification for this model."""
        return self._spec

    @property
    @abstractmethod
    def nn_module(self) -> Any:
        """Underlying torch.nn.Module instance."""

    @property
    def device(self) -> str:
        """Resolved execution device (e.g. 'cuda', 'cuda:0', or 'cpu')."""
        return self._device

    @property
    def precision(self) -> str:
        """Effective inference precision ('fp32' or 'fp16')."""
        return self._precision

    @property
    def weight_dir(self) -> Path:
        """Resolved local weight cache directory for this backend."""
        return self._weight_dir

    @property
    def is_loaded(self) -> bool:
        """Return True while the underlying model remains loaded in memory."""
        return not self._unloaded

    def _ensure_loaded(self) -> None:
        if self._unloaded:
            raise RuntimeError(f"Model adapter for {self._spec.name!r} has been unloaded.")

    def _label_name(self, index: int) -> str:
        return self._categories.get(int(index), f"class_{int(index)}")

    def _use_cuda_fp16(self) -> bool:
        return self._precision == "fp16" and self._device.startswith("cuda")

    @contextlib.contextmanager
    def _autocast_context(self) -> Iterator[None]:
        if self._use_cuda_fp16():
            import torch

            with torch.amp.autocast("cuda", dtype=torch.float16):
                yield
        else:
            yield

    @abstractmethod
    def preprocess(self, images: Any, *, already_normalized: bool = False) -> Any:
        """Prepare raw images into the input structure expected by nn_module on self.device."""

    @abstractmethod
    def predict(
        self,
        images: Any,
        score_threshold: float = 0.25,
        topk: int = 5,
        *,
        already_normalized: bool = False,
    ) -> ClassificationOutput | DetectionOutput | list[DetectionOutput]:
        """Run inference and return standardized ClassificationOutput or DetectionOutput."""

    def _release_backend_resources(self) -> None:
        """Hook for subclasses to move modules off GPU and clear internal references."""

    def unload(self, *, reset_peak_stats: bool = True) -> None:
        """Move model off GPU, synchronize CUDA, drop references, and clear VRAM cache.

        Callers recording peak VRAM should read ``torch.cuda.max_memory_allocated()``
        before calling ``unload()`` or pass ``reset_peak_stats=False``.
        """
        if self._unloaded:
            return
        self._release_backend_resources()
        self._unloaded = True
        gc.collect()
        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                if reset_peak_stats:
                    torch.cuda.reset_peak_memory_stats()

    def __enter__(self) -> BaseModelAdapter:
        self._ensure_loaded()
        return self

    def __exit__(self, *_: Any) -> None:
        self.unload()


class _ImageClassificationAdapter(BaseModelAdapter):
    """Shared classification implementation for Torchvision and timm models."""

    def __init__(
        self,
        spec: ModelSpec,
        model: Any,
        *,
        device: str,
        precision: str,
        weight_dir: Path,
        categories: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            spec,
            device=device,
            precision=precision,
            weight_dir=weight_dir,
            categories=categories,
        )
        self._model: Any = model

    @property
    def nn_module(self) -> Any:
        self._ensure_loaded()
        return self._model

    def preprocess(self, images: Any, *, already_normalized: bool = False) -> Any:
        self._ensure_loaded()
        import torch

        raw_items, _ = _unpack_image_items(images)
        target_size = self._spec.input_size or (224, 224)
        mean = torch.tensor(self._spec.mean, dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor(self._spec.std, dtype=torch.float32).view(3, 1, 1)

        processed: list[Any] = []
        for item in raw_items:
            tensor_chw = _single_item_to_rgb_tensor(item, already_normalized=already_normalized)
            tensor_chw = tensor_chw.cpu()
            if not (already_normalized and (int(tensor_chw.shape[1]), int(tensor_chw.shape[2])) == tuple(target_size)):
                tensor_chw = _resize_short_and_center_crop(
                    tensor_chw,
                    target_size,
                    crop_pct=self._spec.crop_pct,
                )
            if not already_normalized:
                tensor_chw = (tensor_chw - mean) / std
            processed.append(tensor_chw)

        batch = torch.stack(processed, dim=0)
        return batch.to(device=self._device, dtype=torch.float32)

    def predict(
        self,
        images: Any,
        score_threshold: float = 0.25,
        topk: int = 5,
        *,
        already_normalized: bool = False,
    ) -> ClassificationOutput:
        del score_threshold
        self._ensure_loaded()
        import torch

        batch = self.preprocess(images, already_normalized=already_normalized)
        use_fp16 = self._use_cuda_fp16()
        try:
            with torch.no_grad(), self._autocast_context():
                logits = self._model(batch)
        except RuntimeError as exc:
            if use_fp16:
                raise FP16InferenceError(
                    f"FP16 inference failed for {self._spec.name!r}: {exc}"
                ) from exc
            raise

        if use_fp16:
            _check_finite_under_fp16(logits, model_name=self._spec.name, tensor_name="logits")

        logits_cpu = logits.detach().to(dtype=torch.float32).cpu()
        probs_cpu = torch.softmax(logits_cpu, dim=-1)
        k = min(max(1, int(topk)), int(logits_cpu.shape[-1]))
        topk_scores, topk_indices = torch.topk(probs_cpu, k=k, dim=-1)

        topk_labels: list[list[str]] = [
            [self._label_name(int(idx)) for idx in row.tolist()]
            for row in topk_indices
        ]
        return ClassificationOutput(
            logits=logits_cpu,
            probs=probs_cpu,
            topk_indices=topk_indices,
            topk_scores=topk_scores,
            topk_labels=topk_labels,
        )

    def _release_backend_resources(self) -> None:
        if self._model is not None:
            if self._device.startswith("cuda"):
                try:
                    self._model.to("cpu")
                except Exception:
                    pass
            self._model = None


class TorchvisionClassificationAdapter(_ImageClassificationAdapter):
    """Adapter for Torchvision image classification models."""


class TimmClassificationAdapter(_ImageClassificationAdapter):
    """Adapter for timm image classification models."""


class TorchvisionDetectionAdapter(BaseModelAdapter):
    """Adapter for Torchvision object detection models (e.g. Faster R-CNN)."""

    def __init__(
        self,
        spec: ModelSpec,
        model: Any,
        *,
        device: str,
        precision: str,
        weight_dir: Path,
        categories: Sequence[str] | None = None,
    ) -> None:
        super().__init__(
            spec,
            device=device,
            precision=precision,
            weight_dir=weight_dir,
            categories=categories,
        )
        self._model: Any = model

    @property
    def nn_module(self) -> Any:
        self._ensure_loaded()
        return self._model

    def preprocess(self, images: Any, *, already_normalized: bool = False) -> list[Any]:
        self._ensure_loaded()
        import torch

        raw_items, _ = _unpack_image_items(images)
        tensors: list[Any] = []
        for item in raw_items:
            tensor_chw = _single_item_to_rgb_tensor(item, already_normalized=already_normalized)
            tensors.append(tensor_chw.to(device=self._device, dtype=torch.float32))
        return tensors

    def predict(
        self,
        images: Any,
        score_threshold: float = 0.25,
        topk: int = 5,
        *,
        already_normalized: bool = False,
    ) -> DetectionOutput | list[DetectionOutput]:
        del topk
        self._ensure_loaded()
        import torch

        is_batch = _is_batch_input(images)
        tensor_list = self.preprocess(images, already_normalized=already_normalized)
        use_fp16 = self._use_cuda_fp16()

        try:
            with torch.no_grad(), self._autocast_context():
                raw_results = self._model(tensor_list)
        except RuntimeError as exc:
            if use_fp16:
                raise FP16InferenceError(
                    f"FP16 inference failed for {self._spec.name!r}: {exc}"
                ) from exc
            raise

        outputs: list[DetectionOutput] = []
        for raw in raw_results:
            boxes_raw = raw["boxes"]
            scores_raw = raw["scores"]
            labels_raw = raw["labels"]
            if use_fp16:
                _check_finite_under_fp16(boxes_raw, model_name=self._spec.name, tensor_name="boxes")
                _check_finite_under_fp16(scores_raw, model_name=self._spec.name, tensor_name="scores")

            boxes_cpu = boxes_raw.detach().to(dtype=torch.float32).cpu()
            scores_cpu = scores_raw.detach().to(dtype=torch.float32).cpu()
            labels_cpu = labels_raw.detach().to(dtype=torch.int64).cpu()

            raw_cpu = {
                "boxes": boxes_cpu,
                "scores": scores_cpu,
                "labels": labels_cpu,
            }

            keep = scores_cpu >= float(score_threshold)
            boxes_kept = boxes_cpu[keep]
            scores_kept = scores_cpu[keep]
            labels_kept = labels_cpu[keep]

            if scores_kept.numel() > 1:
                order = torch.argsort(scores_kept, descending=True)
                boxes_kept = boxes_kept[order]
                scores_kept = scores_kept[order]
                labels_kept = labels_kept[order]

            names = [self._label_name(int(lbl)) for lbl in labels_kept.tolist()]
            outputs.append(
                DetectionOutput(
                    boxes_xyxy=boxes_kept.reshape(-1, 4),
                    scores=scores_kept,
                    labels=labels_kept,
                    label_names=names,
                    raw_outputs=raw_cpu,
                )
            )

        return outputs if is_batch else outputs[0]

    def _release_backend_resources(self) -> None:
        if self._model is not None:
            if self._device.startswith("cuda"):
                try:
                    self._model.to("cpu")
                except Exception:
                    pass
            self._model = None


class UltralyticsDetectionAdapter(BaseModelAdapter):
    """Adapter for Ultralytics YOLO object detectors with strict path isolation."""

    def __init__(
        self,
        spec: ModelSpec,
        yolo_model: Any,
        *,
        device: str,
        precision: str,
        weight_dir: Path,
        runs_project_dir: Path,
    ) -> None:
        raw_names = getattr(yolo_model, "names", None) or {}
        categories: list[str] | None = None
        if isinstance(raw_names, dict) and raw_names:
            max_id = max(int(k) for k in raw_names.keys())
            categories = [str(raw_names.get(i, f"class_{i}")) for i in range(max_id + 1)]
        elif isinstance(raw_names, (list, tuple)):
            categories = [str(x) for x in raw_names]

        super().__init__(
            spec,
            device=device,
            precision=precision,
            weight_dir=weight_dir,
            categories=categories,
        )
        self._yolo: Any = yolo_model
        self._runs_project_dir = runs_project_dir

    @property
    def nn_module(self) -> Any:
        self._ensure_loaded()
        return self._yolo.model

    def preprocess(self, images: Any, *, already_normalized: bool = False) -> Any:
        self._ensure_loaded()
        import torch
        import torch.nn.functional as F

        raw_items, _ = _unpack_image_items(images)
        target_size = self._spec.input_size or (640, 640)
        processed: list[Any] = []
        for item in raw_items:
            tensor_chw = _single_item_to_rgb_tensor(item, already_normalized=already_normalized)
            tensor_chw = tensor_chw.cpu()
            if (int(tensor_chw.shape[1]), int(tensor_chw.shape[2])) != tuple(target_size):
                tensor_chw = F.interpolate(
                    tensor_chw.unsqueeze(0),
                    size=tuple(target_size),
                    mode="bilinear",
                    align_corners=False,
                    antialias=True,
                ).squeeze(0)
            if not already_normalized:
                tensor_chw = tensor_chw.clamp(0.0, 1.0)
            processed.append(tensor_chw)

        batch = torch.stack(processed, dim=0)
        return batch.to(device=self._device, dtype=torch.float32)

    def predict(
        self,
        images: Any,
        score_threshold: float = 0.25,
        topk: int = 5,
        *,
        already_normalized: bool = False,
    ) -> DetectionOutput | list[DetectionOutput]:
        del topk, already_normalized
        self._ensure_loaded()
        import torch

        pil_images, is_batch = _coerce_to_pil_list(images)
        use_fp16 = self._use_cuda_fp16()
        imgsz = self._spec.input_size[0] if self._spec.input_size else 640

        predict_kwargs: dict[str, Any] = {
            "source": pil_images,
            "conf": float(score_threshold),
            "imgsz": imgsz,
            "device": self._device,
            "verbose": False,
            "save": False,
            "project": str(self._runs_project_dir),
        }
        try:
            with self._autocast_context():
                results = self._yolo.predict(**predict_kwargs)
        except RuntimeError as exc:
            if use_fp16:
                raise FP16InferenceError(
                    f"FP16 inference failed for {self._spec.name!r}: {exc}"
                ) from exc
            raise

        outputs: list[DetectionOutput] = []
        for res in results:
            res_names = getattr(res, "names", None) or {}
            boxes_obj = getattr(res, "boxes", None)
            if boxes_obj is None or len(boxes_obj) == 0:
                outputs.append(
                    DetectionOutput(
                        boxes_xyxy=torch.empty((0, 4), dtype=torch.float32),
                        scores=torch.empty((0,), dtype=torch.float32),
                        labels=torch.empty((0,), dtype=torch.int64),
                        label_names=[],
                        raw_outputs=res,
                    )
                )
                continue

            xyxy_raw = boxes_obj.xyxy
            conf_raw = boxes_obj.conf
            cls_raw = boxes_obj.cls
            if use_fp16:
                _check_finite_under_fp16(xyxy_raw, model_name=self._spec.name, tensor_name="boxes")
                _check_finite_under_fp16(conf_raw, model_name=self._spec.name, tensor_name="scores")

            boxes_cpu = xyxy_raw.detach().to(dtype=torch.float32).cpu().reshape(-1, 4)
            scores_cpu = conf_raw.detach().to(dtype=torch.float32).cpu().reshape(-1)
            labels_cpu = cls_raw.detach().to(dtype=torch.int64).cpu().reshape(-1)

            if scores_cpu.numel() > 1:
                order = torch.argsort(scores_cpu, descending=True)
                boxes_cpu = boxes_cpu[order]
                scores_cpu = scores_cpu[order]
                labels_cpu = labels_cpu[order]

            names: list[str] = []
            for lbl in labels_cpu.tolist():
                if isinstance(res_names, dict) and lbl in res_names:
                    names.append(str(res_names[lbl]))
                else:
                    names.append(self._label_name(lbl))

            outputs.append(
                DetectionOutput(
                    boxes_xyxy=boxes_cpu,
                    scores=scores_cpu,
                    labels=labels_cpu,
                    label_names=names,
                    raw_outputs=res,
                )
            )

        return outputs if is_batch else outputs[0]

    def _release_backend_resources(self) -> None:
        if self._yolo is not None:
            model = getattr(self._yolo, "model", None)
            if model is not None and self._device.startswith("cuda"):
                try:
                    model.to("cpu")
                except Exception:
                    pass
            self._yolo = None


class HuggingFaceDetectionAdapter(BaseModelAdapter):
    """Adapter for Hugging Face transformers object detection models (e.g. DETR)."""

    def __init__(
        self,
        spec: ModelSpec,
        model: Any,
        processor: Any,
        *,
        device: str,
        precision: str,
        weight_dir: Path,
    ) -> None:
        id2label = getattr(getattr(model, "config", None), "id2label", None) or {}
        categories: list[str] | None = None
        if isinstance(id2label, dict) and id2label:
            int_map = {int(k): str(v) for k, v in id2label.items()}
            max_id = max(int_map.keys())
            categories = [int_map.get(i, f"class_{i}") for i in range(max_id + 1)]

        super().__init__(
            spec,
            device=device,
            precision=precision,
            weight_dir=weight_dir,
            categories=categories,
        )
        self._model: Any = model
        self._processor: Any = processor

    @property
    def nn_module(self) -> Any:
        self._ensure_loaded()
        return self._model

    def preprocess(self, images: Any, *, already_normalized: bool = False) -> dict[str, Any]:
        del already_normalized
        self._ensure_loaded()
        pil_images, _ = _coerce_to_pil_list(images)
        encoded = self._processor(images=pil_images, return_tensors="pt")
        return {
            key: value.to(device=self._device) if hasattr(value, "to") else value
            for key, value in encoded.items()
        }

    def predict(
        self,
        images: Any,
        score_threshold: float = 0.25,
        topk: int = 5,
        *,
        already_normalized: bool = False,
    ) -> DetectionOutput | list[DetectionOutput]:
        del topk, already_normalized
        self._ensure_loaded()
        import torch

        pil_images, is_batch = _coerce_to_pil_list(images)
        target_sizes = torch.tensor(
            [(im.height, im.width) for im in pil_images],
            dtype=torch.int64,
        )
        encoded = self._processor(images=pil_images, return_tensors="pt")
        inputs = {
            key: value.to(device=self._device) if hasattr(value, "to") else value
            for key, value in encoded.items()
        }

        use_fp16 = self._use_cuda_fp16()
        try:
            with torch.no_grad(), self._autocast_context():
                raw_outputs = self._model(**inputs)
        except RuntimeError as exc:
            if use_fp16:
                raise FP16InferenceError(
                    f"FP16 inference failed for {self._spec.name!r}: {exc}"
                ) from exc
            raise

        if use_fp16:
            _check_finite_under_fp16(
                raw_outputs.logits, model_name=self._spec.name, tensor_name="logits"
            )
            _check_finite_under_fp16(
                raw_outputs.pred_boxes, model_name=self._spec.name, tensor_name="pred_boxes"
            )

        logits_cpu = raw_outputs.logits.detach().to(dtype=torch.float32).cpu()
        pred_boxes_cpu = raw_outputs.pred_boxes.detach().to(dtype=torch.float32).cpu()
        post_input = SimpleNamespace(logits=logits_cpu, pred_boxes=pred_boxes_cpu)
        processed = self._processor.post_process_object_detection(
            post_input,
            threshold=float(score_threshold),
            target_sizes=target_sizes,
        )

        outputs: list[DetectionOutput] = []
        for idx, result in enumerate(processed):
            boxes_cpu = result["boxes"].detach().to(dtype=torch.float32).cpu().reshape(-1, 4)
            scores_cpu = result["scores"].detach().to(dtype=torch.float32).cpu().reshape(-1)
            labels_cpu = result["labels"].detach().to(dtype=torch.int64).cpu().reshape(-1)

            if scores_cpu.numel() > 1:
                order = torch.argsort(scores_cpu, descending=True)
                boxes_cpu = boxes_cpu[order]
                scores_cpu = scores_cpu[order]
                labels_cpu = labels_cpu[order]

            names = [self._label_name(int(lbl)) for lbl in labels_cpu.tolist()]
            raw_item = {
                "logits": logits_cpu[idx],
                "pred_boxes": pred_boxes_cpu[idx],
            }
            outputs.append(
                DetectionOutput(
                    boxes_xyxy=boxes_cpu,
                    scores=scores_cpu,
                    labels=labels_cpu,
                    label_names=names,
                    raw_outputs=raw_item,
                )
            )

        return outputs if is_batch else outputs[0]

    def _release_backend_resources(self) -> None:
        if self._model is not None:
            if self._device.startswith("cuda"):
                try:
                    self._model.to("cpu")
                except Exception:
                    pass
            self._model = None
        self._processor = None


def _build_torchvision_adapter(
    spec: ModelSpec,
    *,
    device: str,
    precision: str,
    pretrained: bool,
    weight_dir: Path,
) -> BaseModelAdapter:
    with _scoped_hub_cache(weight_dir):
        import torchvision.models as tv_models
        import torchvision.models.detection as tv_detection

        _sync_hub_cache_after_import(weight_dir)

        weights_enum = tv_models.get_weight(spec.weights)
        categories = weights_enum.meta.get("categories")

        if spec.task == "classification":
            builder = getattr(tv_models, spec.model_id, None)
            if builder is None:
                raise ValueError(f"Unknown torchvision classification model_id {spec.model_id!r}")
            model = builder(weights=weights_enum if pretrained else None)
            model.to(device).eval()
            return TorchvisionClassificationAdapter(
                spec,
                model,
                device=device,
                precision=precision,
                weight_dir=weight_dir,
                categories=categories,
            )

        if spec.task == "detection":
            builder = getattr(tv_detection, spec.model_id, None)
            if builder is None:
                raise ValueError(f"Unknown torchvision detection model_id {spec.model_id!r}")
            if pretrained:
                model = builder(weights=weights_enum)
            else:
                model = builder(weights=None, weights_backbone=None)
            model.to(device).eval()
            return TorchvisionDetectionAdapter(
                spec,
                model,
                device=device,
                precision=precision,
                weight_dir=weight_dir,
                categories=categories,
            )

        raise ValueError(f"Unsupported torchvision task {spec.task!r} for {spec.name!r}")


def _build_timm_adapter(
    spec: ModelSpec,
    *,
    device: str,
    precision: str,
    pretrained: bool,
    weight_dir: Path,
) -> BaseModelAdapter:
    if spec.task != "classification":
        raise ValueError(f"Unsupported timm task {spec.task!r} for {spec.name!r}")

    with _scoped_hub_cache(weight_dir):
        import timm

        _sync_hub_cache_after_import(weight_dir)
        timm_target = spec.weights if pretrained else spec.model_id
        model = timm.create_model(
            timm_target,
            pretrained=pretrained,
            num_classes=spec.num_classes,
        )
        model.to(device).eval()

    categories = _default_imagenet_categories(spec.num_classes)
    return TimmClassificationAdapter(
        spec,
        model,
        device=device,
        precision=precision,
        weight_dir=weight_dir,
        categories=categories,
    )


def _build_ultralytics_adapter(
    spec: ModelSpec,
    *,
    device: str,
    precision: str,
    pretrained: bool,
    model_root: Path,
    weight_dir: Path,
    runs_root: Path,
    persist_settings: bool = True,
) -> BaseModelAdapter:
    if spec.task != "detection":
        raise ValueError(f"Unsupported ultralytics task {spec.task!r} for {spec.name!r}")

    weight_dir.mkdir(parents=True, exist_ok=True)
    runs_project_dir = (runs_root / "ultralytics").resolve()
    runs_project_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO

    if persist_settings:
        from ultralytics import settings as yolo_settings

        yolo_settings.update(
            {
                "weights_dir": str(weight_dir),
                "runs_dir": str(runs_project_dir),
            }
        )

    if pretrained:
        explicit_weight_path = spec.ultralytics_weight_path(model_root)
        explicit_weight_path.parent.mkdir(parents=True, exist_ok=True)
        yolo_model = YOLO(str(explicit_weight_path))
    else:
        yolo_model = YOLO(f"{spec.model_id}.yaml")

    yolo_model.model.to(device).eval()
    return UltralyticsDetectionAdapter(
        spec,
        yolo_model,
        device=device,
        precision=precision,
        weight_dir=weight_dir,
        runs_project_dir=runs_project_dir,
    )


def _build_huggingface_adapter(
    spec: ModelSpec,
    *,
    device: str,
    precision: str,
    pretrained: bool,
    weight_dir: Path,
) -> BaseModelAdapter:
    if spec.task != "detection":
        raise ValueError(f"Unsupported huggingface task {spec.task!r} for {spec.name!r}")

    with _scoped_hub_cache(weight_dir):
        from transformers import (
            AutoImageProcessor,
            AutoModelForObjectDetection,
            DetrConfig,
            DetrForObjectDetection,
            DetrImageProcessor,
        )

        _sync_hub_cache_after_import(weight_dir)

        if pretrained:
            processor = AutoImageProcessor.from_pretrained(
                spec.model_id,
                cache_dir=str(weight_dir),
            )
            model = AutoModelForObjectDetection.from_pretrained(
                spec.model_id,
                cache_dir=str(weight_dir),
            )
        else:
            config = DetrConfig(
                use_pretrained_backbone=False,
                num_labels=spec.num_classes,
            )
            model = DetrForObjectDetection(config)
            processor = DetrImageProcessor(
                size={"shortest_edge": 256, "longest_edge": 512},
                image_mean=list(spec.mean),
                image_std=list(spec.std),
            )

        model.to(device).eval()

    return HuggingFaceDetectionAdapter(
        spec,
        model,
        processor,
        device=device,
        precision=precision,
        weight_dir=weight_dir,
    )


def load_model(
    name: str,
    device: str | None = None,
    precision: str = "fp32",
    pretrained: bool = True,
    *,
    registry_path: Path | str | None = None,
    repo_root: Path | str | None = None,
    model_root: Path | str | None = None,
) -> BaseModelAdapter:
    """Bootstrap caches, resolve registry spec, and instantiate a unified model adapter.

    Calls ``cvwb.env.bootstrap(create_dirs=True)`` before lazily importing ``torch``,
    ``torchvision``, ``timm``, ``ultralytics``, or ``transformers``.
    """
    normalized_precision = precision.lower().strip()
    if normalized_precision not in VALID_PRECISIONS:
        raise ValueError(
            f"Unsupported precision {precision!r}. Expected one of {sorted(VALID_PRECISIONS)}."
        )

    if not _BOOTSTRAPPED_ROOTS:
        cfg = bootstrap(repo_root=repo_root, create_dirs=True)
        _BOOTSTRAPPED_ROOTS.add(cfg.repo_root)
    else:
        cfg = load_config(repo_root=repo_root, apply_env=True, create_dirs=True)
        if cfg.repo_root not in _BOOTSTRAPPED_ROOTS:
            cfg = bootstrap(repo_root=cfg.repo_root, create_dirs=True)
            _BOOTSTRAPPED_ROOTS.add(cfg.repo_root)
    registry = load_model_registry(registry_path=registry_path, repo_root=cfg.repo_root)
    spec = registry.get(name)

    effective_model_root = (
        Path(model_root).expanduser().resolve()
        if model_root is not None
        else cfg.paths.model_root
    )
    weight_dir = spec.weight_dir(effective_model_root)
    weight_dir.mkdir(parents=True, exist_ok=True)

    resolved_device = resolve_device(device or "auto")

    effective_precision = normalized_precision
    if normalized_precision == "fp16" and not resolved_device.startswith("cuda"):
        warnings.warn(
            f"Precision 'fp16' requested for {spec.name!r} on device {resolved_device!r}; "
            "CUDA is unavailable, falling back to 'fp32'.",
            RuntimeWarning,
            stacklevel=2,
        )
        effective_precision = "fp32"
    elif effective_precision == "fp16" and not spec.fp16_verified:
        note = f" ({spec.fp16_notes})" if spec.fp16_notes else ""
        warnings.warn(
            f"Model {spec.name!r} is marked fp16_verified=False{note}; "
            "CUDA float16 autocast may raise FP16InferenceError.",
            RuntimeWarning,
            stacklevel=2,
        )

    if spec.library == "torchvision":
        return _build_torchvision_adapter(
            spec,
            device=resolved_device,
            precision=effective_precision,
            pretrained=pretrained,
            weight_dir=weight_dir,
        )
    if spec.library == "timm":
        return _build_timm_adapter(
            spec,
            device=resolved_device,
            precision=effective_precision,
            pretrained=pretrained,
            weight_dir=weight_dir,
        )
    if spec.library == "ultralytics":
        is_default_root = effective_model_root == cfg.paths.model_root.resolve()
        return _build_ultralytics_adapter(
            spec,
            device=resolved_device,
            precision=effective_precision,
            pretrained=pretrained,
            model_root=effective_model_root,
            weight_dir=weight_dir,
            runs_root=cfg.paths.runs_root,
            persist_settings=is_default_root,
        )
    if spec.library == "huggingface":
        return _build_huggingface_adapter(
            spec,
            device=resolved_device,
            precision=effective_precision,
            pretrained=pretrained,
            weight_dir=weight_dir,
        )

    raise ValueError(f"Unsupported model library {spec.library!r} for {spec.name!r}")
