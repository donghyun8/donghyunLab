"""Windows spawn-safe local PyTorch Dataset/DataLoader helpers and diagnostic CNN trainer."""

from __future__ import annotations

import json
import math
import pickle
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import torch.nn as nn
from PIL import Image

from cvwb.config import load_config
from cvwb.env import resolve_device

CIFAR10_MEAN: tuple[float, float, float] = (0.4914, 0.4822, 0.4465)
CIFAR10_STD: tuple[float, float, float] = (0.2470, 0.2435, 0.2616)

CIFAR100_MEAN: tuple[float, float, float] = (0.5071, 0.4867, 0.4408)
CIFAR100_STD: tuple[float, float, float] = (0.2675, 0.2565, 0.2761)

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})

IMAGENETTE_SYNSET_TO_LABEL: dict[str, str] = {
    "n01440764": "tench",
    "n02102040": "English springer",
    "n02979186": "cassette player",
    "n03000684": "chain saw",
    "n03028079": "church",
    "n03394916": "French horn",
    "n03417042": "garbage truck",
    "n03425413": "gas pump",
    "n03445777": "golf ball",
    "n03888257": "parachute",
}

IMAGENETTE_SYNSET_TO_IMAGENET_IDX: dict[str, int] = {
    "n01440764": 0,
    "n02102040": 217,
    "n02979186": 482,
    "n03000684": 491,
    "n03028079": 497,
    "n03394916": 566,
    "n03417042": 569,
    "n03425413": 571,
    "n03445777": 574,
    "n03888257": 701,
}

# Official MS COCO 2017 mapping from contiguous 0..79 index to 91-class category_id (1..90).
COCO_80_TO_91_CATEGORY_IDS: tuple[int, ...] = (
    1, 2, 3, 4, 5, 6, 7, 8, 9, 10,
    11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
    22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
    35, 36, 37, 38, 39, 40, 41, 42, 43, 44,
    46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
    56, 57, 58, 59, 60, 61, 62, 63, 64, 65,
    67, 70, 72, 73, 74, 75, 76, 77, 78, 79,
    80, 81, 82, 84, 85, 86, 87, 88, 89, 90,
)


def seed_everything(seed: int = 42, deterministic: bool = False) -> None:
    """Fix Python, NumPy, and PyTorch random seeds for reproducible experiments."""
    import torch

    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """Top-level Windows spawn-safe DataLoader worker_init_fn."""
    import torch

    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def resolve_data_root(data_root: Path | str | None = None, profile: str | None = None) -> Path:
    """Resolve the local datasets directory using cvwb.config when not explicitly given."""
    if data_root is not None:
        return Path(data_root).expanduser().resolve()
    cfg = load_config(profile=profile, apply_env=False, create_dirs=False)
    return cfg.paths.data_root


def _stratified_subsample_indices(
    labels: Sequence[int],
    max_samples: int,
    seed: int = 42,
) -> list[int]:
    """Deterministically draw up to max_samples indices balanced across class labels."""
    total = len(labels)
    if max_samples >= total:
        return list(range(total))
    if max_samples <= 0:
        return []

    by_class: dict[int, list[int]] = {}
    for idx, lbl in enumerate(labels):
        by_class.setdefault(int(lbl), []).append(idx)

    rng = np.random.default_rng(int(seed))
    classes = sorted(by_class.keys())
    for cls in classes:
        rng.shuffle(by_class[cls])

    selected: list[int] = []
    pointers = {cls: 0 for cls in classes}
    while len(selected) < max_samples:
        progressed = False
        for cls in classes:
            ptr = pointers[cls]
            bucket = by_class[cls]
            if ptr < len(bucket):
                selected.append(bucket[ptr])
                pointers[cls] = ptr + 1
                progressed = True
                if len(selected) >= max_samples:
                    break
        if not progressed:
            break
    return sorted(selected)


class ImageToNormalizedTensor:
    """Top-level picklable image-to-tensor transform safe under Windows spawn workers."""

    def __init__(
        self,
        size: tuple[int, int] | None = None,
        mean: tuple[float, float, float] | None = None,
        std: tuple[float, float, float] | None = None,
    ) -> None:
        self.size = (int(size[0]), int(size[1])) if size is not None else None
        self.mean = tuple(float(v) for v in mean) if mean is not None else None
        self.std = tuple(float(v) for v in std) if std is not None else None

    def __call__(self, image: Image.Image | np.ndarray) -> Any:
        import torch

        if isinstance(image, np.ndarray):
            pil_img = Image.fromarray(image, mode="RGB")
        else:
            pil_img = image.convert("RGB")

        if self.size is not None:
            # PIL expects (width, height), while self.size is (height, width).
            pil_img = pil_img.resize((self.size[1], self.size[0]), Image.Resampling.BILINEAR)

        arr = np.asarray(pil_img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        if self.mean is not None and self.std is not None:
            mean_t = torch.tensor(self.mean, dtype=torch.float32).view(3, 1, 1)
            std_t = torch.tensor(self.std, dtype=torch.float32).view(3, 1, 1)
            tensor = (tensor - mean_t) / std_t
        return tensor


class CIFAR10AlbumentationsTransform:
    """Picklable Albumentations transform wrapper for CIFAR-10/100 under Windows spawn."""

    def __init__(
        self,
        train: bool = True,
        augment: bool = True,
        mean: tuple[float, float, float] = CIFAR10_MEAN,
        std: tuple[float, float, float] = CIFAR10_STD,
    ) -> None:
        self.train = bool(train)
        self.augment = bool(augment)
        self.mean = tuple(float(v) for v in mean)
        self.std = tuple(float(v) for v in std)
        self._pipeline: Any = None

    def build_visual_pipeline(self) -> Any:
        """Build an Albumentations Compose pipeline operating in uint8 RGB space."""
        import albumentations as A

        if self.train and self.augment:
            return A.Compose(
                [
                    A.PadIfNeeded(min_height=40, min_width=40, border_mode=0, p=1.0),
                    A.RandomCrop(height=32, width=32, p=1.0),
                    A.HorizontalFlip(p=0.5),
                    A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05, p=0.4),
                ]
            )
        return A.Compose([])

    def _get_pipeline(self) -> Any:
        if self._pipeline is None:
            self._pipeline = self.build_visual_pipeline()
        return self._pipeline

    def __getstate__(self) -> dict[str, Any]:
        return {
            "train": self.train,
            "augment": self.augment,
            "mean": self.mean,
            "std": self.std,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.train = state["train"]
        self.augment = state["augment"]
        self.mean = state["mean"]
        self.std = state["std"]
        self._pipeline = None

    def __call__(self, image: np.ndarray | Image.Image) -> Any:
        import torch

        arr = np.asarray(image, dtype=np.uint8)
        pipeline = self._get_pipeline()
        aug_img = pipeline(image=arr)["image"]
        arr_f = np.asarray(aug_img, dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr_f).permute(2, 0, 1).contiguous()
        mean_t = torch.tensor(self.mean, dtype=torch.float32).view(3, 1, 1)
        std_t = torch.tensor(self.std, dtype=torch.float32).view(3, 1, 1)
        return (tensor - mean_t) / std_t


class LocalCIFAR10Dataset:
    """Windows spawn-safe local CIFAR-10 PyTorch Dataset reading downloaded pickle batches."""

    def __init__(
        self,
        data_root: Path | str | None = None,
        split: str = "train",
        transform: Callable[[np.ndarray], Any] | None = None,
        max_samples: int | None = None,
        stratified: bool = True,
        seed: int = 42,
    ) -> None:
        resolved_root = resolve_data_root(data_root)
        self.batches_dir = (resolved_root / "cifar10" / "cifar-10-batches-py").resolve()
        if not self.batches_dir.is_dir():
            raise FileNotFoundError(
                f"CIFAR-10 directory not found: {self.batches_dir}. "
                "Download first via `python scripts/download_dataset.py cifar10`."
            )

        self.split = split.lower().strip()
        if self.split == "train":
            batch_files = [self.batches_dir / f"data_batch_{i}" for i in range(1, 6)]
        elif self.split in ("test", "val"):
            batch_files = [self.batches_dir / "test_batch"]
        else:
            raise ValueError(f"Unsupported CIFAR-10 split {split!r}; expected 'train' or 'test'.")

        meta_path = self.batches_dir / "batches.meta"
        with meta_path.open("rb") as handle:
            meta = pickle.load(handle, encoding="latin1")
        self.class_names: list[str] = [str(name) for name in meta["label_names"]]

        chunks: list[np.ndarray] = []
        label_list: list[int] = []
        for batch_file in batch_files:
            if not batch_file.is_file():
                raise FileNotFoundError(f"Missing CIFAR-10 batch file: {batch_file}")
            with batch_file.open("rb") as handle:
                payload = pickle.load(handle, encoding="latin1")
            raw = np.asarray(payload["data"], dtype=np.uint8)
            imgs = raw.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
            chunks.append(imgs)
            label_list.extend(int(v) for v in payload["labels"])

        images = np.concatenate(chunks, axis=0)
        labels = np.asarray(label_list, dtype=np.int64)

        if max_samples is not None and max_samples < len(labels):
            if stratified:
                idx = _stratified_subsample_indices(labels.tolist(), int(max_samples), seed=seed)
            else:
                idx = list(range(int(max_samples)))
            images = images[idx]
            labels = labels[idx]

        self.images: np.ndarray = np.ascontiguousarray(images)
        self.labels: np.ndarray = labels
        self.transform = transform

    def __len__(self) -> int:
        return int(len(self.labels))

    def get_raw_image(self, index: int) -> np.ndarray:
        """Return raw `(32, 32, 3)` uint8 RGB image without normalization."""
        return self.images[int(index)]

    def __getitem__(self, index: int) -> tuple[Any, int]:
        import torch

        img = self.images[int(index)]
        label = int(self.labels[int(index)])
        if self.transform is not None:
            return self.transform(img), label
        tensor = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
        return tensor, label


class LocalCIFAR100Dataset:
    """Windows spawn-safe local CIFAR-100 PyTorch Dataset reading downloaded pickle archives."""

    def __init__(
        self,
        data_root: Path | str | None = None,
        split: str = "train",
        label_type: str = "fine",
        transform: Callable[[np.ndarray], Any] | None = None,
        max_samples: int | None = None,
        stratified: bool = True,
        seed: int = 42,
    ) -> None:
        resolved_root = resolve_data_root(data_root)
        self.root_dir = (resolved_root / "cifar100" / "cifar-100-python").resolve()
        if not self.root_dir.is_dir():
            raise FileNotFoundError(
                f"CIFAR-100 directory not found: {self.root_dir}. "
                "Download first via `python scripts/download_dataset.py cifar100`."
            )

        self.split = split.lower().strip()
        if self.split == "train":
            split_file = self.root_dir / "train"
        elif self.split in ("test", "val"):
            split_file = self.root_dir / "test"
        else:
            raise ValueError(f"Unsupported CIFAR-100 split {split!r}; expected 'train' or 'test'.")

        self.label_type = label_type.lower().strip()
        if self.label_type not in ("fine", "coarse"):
            raise ValueError(f"Unsupported label_type {label_type!r}; expected 'fine' or 'coarse'.")

        with (self.root_dir / "meta").open("rb") as handle:
            meta = pickle.load(handle, encoding="latin1")
        meta_key = "fine_label_names" if self.label_type == "fine" else "coarse_label_names"
        self.class_names: list[str] = [str(name) for name in meta[meta_key]]

        with split_file.open("rb") as handle:
            payload = pickle.load(handle, encoding="latin1")
        raw = np.asarray(payload["data"], dtype=np.uint8)
        images = raw.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        label_key = "fine_labels" if self.label_type == "fine" else "coarse_labels"
        labels = np.asarray(payload[label_key], dtype=np.int64)

        if max_samples is not None and max_samples < len(labels):
            if stratified:
                idx = _stratified_subsample_indices(labels.tolist(), int(max_samples), seed=seed)
            else:
                idx = list(range(int(max_samples)))
            images = images[idx]
            labels = labels[idx]

        self.images: np.ndarray = np.ascontiguousarray(images)
        self.labels: np.ndarray = labels
        self.transform = transform

    def __len__(self) -> int:
        return int(len(self.labels))

    def get_raw_image(self, index: int) -> np.ndarray:
        """Return raw `(32, 32, 3)` uint8 RGB image without normalization."""
        return self.images[int(index)]

    def __getitem__(self, index: int) -> tuple[Any, int]:
        import torch

        img = self.images[int(index)]
        label = int(self.labels[int(index)])
        if self.transform is not None:
            return self.transform(img), label
        tensor = torch.from_numpy(img.astype(np.float32) / 255.0).permute(2, 0, 1).contiguous()
        return tensor, label


class LocalImagenetteDataset:
    """Windows spawn-safe local Imagenette 320 Dataset supporting local (0..9) or ImageNet-1K labels."""

    def __init__(
        self,
        data_root: Path | str | None = None,
        split: str = "val",
        transform: Callable[[Image.Image], Any] | None = None,
        max_samples: int | None = None,
        label_mode: str = "local",
        return_metadata: bool = False,
        seed: int = 42,
    ) -> None:
        resolved_root = resolve_data_root(data_root)
        self.split = split.lower().strip()
        self.split_dir = (resolved_root / "imagenette" / "imagenette2-320" / self.split).resolve()
        if not self.split_dir.is_dir():
            raise FileNotFoundError(
                f"Imagenette 320 split directory not found: {self.split_dir}. "
                "Download first via `python scripts/download_dataset.py imagenette_320`."
            )

        self.label_mode = label_mode.lower().strip()
        if self.label_mode not in ("local", "imagenet1k"):
            raise ValueError(f"Unsupported label_mode {label_mode!r}; expected 'local' or 'imagenet1k'.")

        class_dirs = sorted(p for p in self.split_dir.iterdir() if p.is_dir())
        self.synsets: list[str] = [p.name for p in class_dirs]
        self.class_names: list[str] = [IMAGENETTE_SYNSET_TO_LABEL.get(s, s) for s in self.synsets]

        records: list[dict[str, Any]] = []
        for local_idx, synset_dir in enumerate(class_dirs):
            synset = synset_dir.name
            label_name = IMAGENETTE_SYNSET_TO_LABEL.get(synset, synset)
            imagenet_idx = IMAGENETTE_SYNSET_TO_IMAGENET_IDX.get(synset, local_idx)
            image_files = sorted(
                p for p in synset_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            for img_path in image_files:
                records.append(
                    {
                        "filepath": str(img_path.resolve()),
                        "synset": synset,
                        "label_name": label_name,
                        "local_idx": local_idx,
                        "imagenet_idx": imagenet_idx,
                    }
                )

        if max_samples is not None and max_samples < len(records):
            strat_labels = [rec["local_idx"] for rec in records]
            chosen = _stratified_subsample_indices(strat_labels, int(max_samples), seed=seed)
            records = [records[i] for i in chosen]

        self.samples: list[dict[str, Any]] = records
        self.transform = transform
        self.return_metadata = bool(return_metadata)

    def __len__(self) -> int:
        return len(self.samples)

    def get_pil_image(self, index: int) -> Image.Image:
        """Open sample at index as an RGB PIL Image."""
        with Image.open(self.samples[int(index)]["filepath"]) as img:
            return img.convert("RGB")

    def __getitem__(self, index: int) -> Any:
        rec = self.samples[int(index)]
        img = self.get_pil_image(index)
        out_img = self.transform(img) if self.transform is not None else img
        target = rec["imagenet_idx"] if self.label_mode == "imagenet1k" else rec["local_idx"]
        if self.return_metadata:
            return out_img, int(target), dict(rec)
        return out_img, int(target)


class LocalCOCODetectionDataset:
    """Windows spawn-safe local MS COCO 2017 Val object detection dataset."""

    def __init__(
        self,
        data_root: Path | str | None = None,
        split: str = "val2017",
        max_samples: int | None = None,
        min_annotations: int = 1,
        exclude_crowd: bool = True,
        transform: Callable[[Image.Image, dict[str, Any]], tuple[Any, dict[str, Any]]] | None = None,
    ) -> None:
        resolved_root = resolve_data_root(data_root)
        self.coco_root = (resolved_root / "coco").resolve()
        self.images_dir = (self.coco_root / split).resolve()
        self.ann_path = (self.coco_root / "annotations" / f"instances_{split}.json").resolve()

        if not self.images_dir.is_dir():
            raise FileNotFoundError(
                f"COCO images directory not found: {self.images_dir}. "
                "Download first via `python scripts/download_dataset.py coco2017`."
            )
        if not self.ann_path.is_file():
            raise FileNotFoundError(
                f"COCO annotation JSON not found: {self.ann_path}. "
                "Download first via `python scripts/download_dataset.py coco2017`."
            )

        with self.ann_path.open("r", encoding="utf-8") as handle:
            coco = json.load(handle)

        self.cat_id_to_name: dict[int, str] = {
            int(c["id"]): str(c["name"]) for c in coco.get("categories", [])
        }
        self.cat_name_to_id: dict[str, int] = {
            name: cid for cid, name in self.cat_id_to_name.items()
        }

        anns_by_img: dict[int, list[dict[str, Any]]] = {}
        for ann in coco.get("annotations", []):
            iscrowd = int(ann.get("iscrowd", 0))
            if exclude_crowd and iscrowd != 0:
                continue
            bx, by, bw, bh = [float(v) for v in ann["bbox"]]
            if bw <= 1.0 or bh <= 1.0:
                continue
            anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

        samples: list[dict[str, Any]] = []
        for img_info in sorted(coco.get("images", []), key=lambda item: int(item["id"])):
            img_id = int(img_info["id"])
            img_path = (self.images_dir / str(img_info["file_name"])).resolve()
            if not img_path.is_file():
                continue
            img_anns = anns_by_img.get(img_id, [])
            if len(img_anns) < int(min_annotations):
                continue

            width = int(img_info["width"])
            height = int(img_info["height"])
            boxes_xyxy: list[list[float]] = []
            boxes_xywh: list[list[float]] = []
            labels: list[int] = []
            label_names: list[str] = []
            areas: list[float] = []
            iscrowds: list[int] = []

            for ann in img_anns:
                bx, by, bw, bh = [float(v) for v in ann["bbox"]]
                x1 = min(max(bx, 0.0), float(width))
                y1 = min(max(by, 0.0), float(height))
                x2 = min(max(bx + bw, x1), float(width))
                y2 = min(max(by + bh, y1), float(height))
                if (x2 - x1) <= 1.0 or (y2 - y1) <= 1.0:
                    continue
                cid = int(ann["category_id"])
                boxes_xyxy.append([x1, y1, x2, y2])
                boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
                labels.append(cid)
                label_names.append(self.cat_id_to_name.get(cid, f"class_{cid}"))
                areas.append(float(ann.get("area", (x2 - x1) * (y2 - y1))))
                iscrowds.append(int(ann.get("iscrowd", 0)))

            if len(boxes_xyxy) < int(min_annotations):
                continue

            samples.append(
                {
                    "image_id": img_id,
                    "filepath": str(img_path),
                    "width": width,
                    "height": height,
                    "boxes_xyxy": np.asarray(boxes_xyxy, dtype=np.float32),
                    "boxes_xywh": np.asarray(boxes_xywh, dtype=np.float32),
                    "labels": np.asarray(labels, dtype=np.int64),
                    "label_names": label_names,
                    "areas": np.asarray(areas, dtype=np.float32),
                    "iscrowd": np.asarray(iscrowds, dtype=np.int64),
                }
            )
            if max_samples is not None and len(samples) >= int(max_samples):
                break

        self.samples: list[dict[str, Any]] = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[Any, dict[str, Any]]:
        rec = self.samples[int(index)]
        with Image.open(rec["filepath"]) as img:
            pil_img = img.convert("RGB")
        target = {
            "image_id": rec["image_id"],
            "filepath": rec["filepath"],
            "width": rec["width"],
            "height": rec["height"],
            "boxes_xyxy": rec["boxes_xyxy"].copy(),
            "boxes_xywh": rec["boxes_xywh"].copy(),
            "labels": rec["labels"].copy(),
            "label_names": list(rec["label_names"]),
            "areas": rec["areas"].copy(),
            "iscrowd": rec["iscrowd"].copy(),
        }
        if self.transform is not None:
            return self.transform(pil_img, target)
        return pil_img, target


def coco_detection_collate_fn(batch: Sequence[tuple[Any, dict[str, Any]]]) -> tuple[list[Any], list[dict[str, Any]]]:
    """Top-level Windows spawn-safe collate function for variable-size COCO detection batches."""
    images = [item[0] for item in batch]
    targets = [item[1] for item in batch]
    return images, targets


def detection_output_to_coco_eval_dict(
    output: Any,
    cat_name_to_id: Mapping[str, int] | None = None,
    library: str | None = None,
) -> dict[str, np.ndarray]:
    """Normalize a DetectionOutput into COCO 91-space category IDs for unified mAP evaluation."""
    boxes = getattr(output, "boxes_xyxy")
    scores = getattr(output, "scores")
    labels = getattr(output, "labels")
    label_names = getattr(output, "label_names", None) or []

    if hasattr(boxes, "detach"):
        boxes = boxes.detach().cpu().numpy()
    if hasattr(scores, "detach"):
        scores = scores.detach().cpu().numpy()
    if hasattr(labels, "detach"):
        labels = labels.detach().cpu().numpy()

    boxes_np = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    scores_np = np.asarray(scores, dtype=np.float32).reshape(-1)
    labels_np = np.asarray(labels, dtype=np.int64).reshape(-1)

    mapped_labels: list[int] = []
    lib = (library or "").lower().strip()
    for idx, raw_lbl in enumerate(labels_np.tolist()):
        if cat_name_to_id is not None and idx < len(label_names):
            name = str(label_names[idx])
            if name in cat_name_to_id:
                mapped_labels.append(int(cat_name_to_id[name]))
                continue
        if lib == "ultralytics" and 0 <= raw_lbl < len(COCO_80_TO_91_CATEGORY_IDS):
            mapped_labels.append(int(COCO_80_TO_91_CATEGORY_IDS[raw_lbl]))
        else:
            mapped_labels.append(int(raw_lbl))

    resolved_names = [
        str(label_names[i]) if i < len(label_names) else str(mapped_labels[i])
        for i in range(len(mapped_labels))
    ]
    return {
        "boxes_xyxy": boxes_np,
        "scores": scores_np,
        "labels": np.asarray(mapped_labels, dtype=np.int64),
        "label_names": resolved_names,
    }


def build_dataloader(
    dataset: Any,
    batch_size: int = 32,
    shuffle: bool = False,
    num_workers: int | None = None,
    pin_memory: bool | None = None,
    persistent_workers: bool = False,
    prefetch_factor: int | None = None,
    drop_last: bool = False,
    collate_fn: Callable[..., Any] | None = None,
    seed: int = 42,
    profile: str | None = None,
) -> Any:
    """Create a Windows spawn-safe PyTorch DataLoader honoring hardware profile defaults."""
    import torch
    from torch.utils.data import DataLoader

    cfg = load_config(profile=profile, apply_env=False, create_dirs=False)
    resolved_workers = int(cfg.profile.num_workers if num_workers is None else num_workers)
    cuda_active = torch.cuda.is_available()
    resolved_pin = bool(cfg.profile.pin_memory if pin_memory is None else pin_memory) and cuda_active

    generator = torch.Generator()
    generator.manual_seed(int(seed))

    kwargs: dict[str, Any] = {
        "batch_size": int(batch_size),
        "shuffle": bool(shuffle),
        "num_workers": resolved_workers,
        "pin_memory": resolved_pin,
        "drop_last": bool(drop_last),
        "generator": generator,
    }
    if collate_fn is not None:
        kwargs["collate_fn"] = collate_fn
    if resolved_workers > 0:
        kwargs["worker_init_fn"] = seed_worker
        kwargs["persistent_workers"] = bool(persistent_workers)
        pf = cfg.profile.prefetch_factor if prefetch_factor is None else int(prefetch_factor)
        if pf is not None and pf > 0:
            kwargs["prefetch_factor"] = int(pf)

    return DataLoader(dataset, **kwargs)


class SmallDiagnosticCNN(nn.Module):
    """Compact 3-stage CNN with named non-inplace ReLU layers for hook diagnostics."""

    def __init__(
        self,
        num_classes: int = 10,
        use_batchnorm: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_classes = int(num_classes)
        self.use_batchnorm = bool(use_batchnorm)
        self.dropout_p = float(dropout)

        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1, bias=not self.use_batchnorm)
        self.bn1 = nn.BatchNorm2d(32) if self.use_batchnorm else nn.Identity()
        self.relu1 = nn.ReLU(inplace=False)

        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=not self.use_batchnorm)
        self.bn2 = nn.BatchNorm2d(64) if self.use_batchnorm else nn.Identity()
        self.relu2 = nn.ReLU(inplace=False)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=not self.use_batchnorm)
        self.bn3 = nn.BatchNorm2d(128) if self.use_batchnorm else nn.Identity()
        self.relu3 = nn.ReLU(inplace=False)

        self.conv4 = nn.Conv2d(128, 128, kernel_size=3, padding=1, bias=not self.use_batchnorm)
        self.bn4 = nn.BatchNorm2d(128) if self.use_batchnorm else nn.Identity()
        self.relu4 = nn.ReLU(inplace=False)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=not self.use_batchnorm)
        self.bn5 = nn.BatchNorm2d(256) if self.use_batchnorm else nn.Identity()
        self.relu5 = nn.ReLU(inplace=False)
        self.pool3 = nn.AdaptiveAvgPool2d((1, 1))

        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(p=self.dropout_p)
        self.fc1 = nn.Linear(256, 128)
        self.relu_fc = nn.ReLU(inplace=False)
        self.fc2 = nn.Linear(128, self.num_classes)

    def forward(self, x: Any) -> Any:
        x = self.relu1(self.bn1(self.conv1(x)))
        x = self.pool1(self.relu2(self.bn2(self.conv2(x))))
        x = self.relu3(self.bn3(self.conv3(x)))
        x = self.pool2(self.relu4(self.bn4(self.conv4(x))))
        x = self.pool3(self.relu5(self.bn5(self.conv5(x))))
        x = self.flatten(x)
        x = self.relu_fc(self.fc1(self.dropout(x)))
        return self.fc2(x)


def build_small_diagnostic_cnn(
    num_classes: int = 10,
    use_batchnorm: bool = True,
    dropout: float = 0.1,
) -> SmallDiagnosticCNN:
    """Instantiate a top-level picklable SmallDiagnosticCNN for hook diagnostics."""
    return SmallDiagnosticCNN(
        num_classes=num_classes,
        use_batchnorm=use_batchnorm,
        dropout=dropout,
    )


@dataclass
class EpochMetrics:
    """Per-epoch training, validation, and gradient/activation diagnostic metrics."""

    epoch: int
    train_loss: float
    train_acc: float
    val_loss: float
    val_acc: float
    epoch_time_sec: float
    mean_grad_norm: float
    max_grad_norm: float
    dead_relu_ratio: float
    has_non_finite: bool = False


@dataclass
class TrainingHistory:
    """Aggregated history and final LayerHookManager report from diagnostic CNN training."""

    epochs: list[EpochMetrics] = field(default_factory=list)
    final_hook_report: Any | None = None
    best_val_acc: float = 0.0
    diverged: bool = False
    divergence_reason: str | None = None


def evaluate_classifier(
    model: Any,
    loader: Any,
    device: str,
    criterion: Any | None = None,
) -> tuple[float, float]:
    """Evaluate average cross-entropy loss and top-1 accuracy on a classification DataLoader."""
    import torch
    import torch.nn as nn

    loss_fn = criterion if criterion is not None else nn.CrossEntropyLoss()
    was_training = bool(getattr(model, "training", False))
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    try:
        with torch.no_grad():
            for inputs, targets in loader:
                inputs = inputs.to(device, non_blocking=True)
                targets = targets.to(device, non_blocking=True)
                logits = model(inputs)
                loss = loss_fn(logits, targets)
                batch_n = int(targets.size(0))
                loss_val = float(loss.item())
                total_loss += (loss_val if math.isfinite(loss_val) else float("nan")) * batch_n
                preds = logits.argmax(dim=1)
                correct += int((preds == targets).sum().item())
                total += batch_n
    finally:
        model.train(was_training)

    if total == 0:
        return 0.0, 0.0
    return total_loss / float(total), correct / float(total)


def train_diagnostic_cnn(
    model: Any,
    train_loader: Any,
    val_loader: Any,
    *,
    epochs: int = 5,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    optimizer_name: str = "adamw",
    device: str = "auto",
    use_amp: bool = False,
    max_grad_norm: float | None = None,
    tb_writer: Any | None = None,
    tb_prefix: str = "train",
    capture_hooks: bool = True,
    seed: int = 42,
) -> TrainingHistory:
    """Train a CNN while logging loss, accuracy, gradient norms, and LayerHookManager stats."""
    import torch
    import torch.nn as nn
    from tools.feature_inspector import LayerHookManager

    seed_everything(seed)
    resolved_device = resolve_device(device)
    model = model.to(resolved_device)

    opt_key = optimizer_name.lower().strip()
    if opt_key == "adamw":
        optimizer: Any = torch.optim.AdamW(model.parameters(), lr=float(lr), weight_decay=float(weight_decay))
    elif opt_key == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=float(lr),
            momentum=0.9,
            weight_decay=float(weight_decay),
        )
    else:
        raise ValueError(f"Unsupported optimizer_name {optimizer_name!r}; expected 'adamw' or 'sgd'.")

    criterion = nn.CrossEntropyLoss()
    amp_active = bool(use_amp) and resolved_device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_active)

    history = TrainingHistory()
    global_step = 0

    for epoch_idx in range(1, int(epochs) + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        grad_norms: list[float] = []
        non_finite = False
        last_batch: tuple[Any, Any] | None = None

        for inputs, targets in train_loader:
            inputs = inputs.to(resolved_device, non_blocking=True)
            targets = targets.to(resolved_device, non_blocking=True)
            last_batch = (inputs, targets)

            optimizer.zero_grad(set_to_none=True)
            if amp_active:
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    logits = model(inputs)
                    loss = criterion(logits, targets)
            else:
                logits = model(inputs)
                loss = criterion(logits, targets)

            loss_val = float(loss.item())
            if not math.isfinite(loss_val):
                non_finite = True
                history.diverged = True
                history.divergence_reason = (
                    f"Non-finite loss ({loss_val}) detected at epoch {epoch_idx}, step {global_step}."
                )
                break

            if amp_active:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
            else:
                loss.backward()

            sq_sum = 0.0
            for param in model.parameters():
                if param.grad is not None:
                    gn = float(param.grad.detach().norm(2).item())
                    if not math.isfinite(gn):
                        non_finite = True
                    else:
                        sq_sum += gn * gn
            total_gn = math.sqrt(sq_sum)
            grad_norms.append(total_gn)

            if non_finite:
                history.diverged = True
                history.divergence_reason = (
                    f"Non-finite gradient detected at epoch {epoch_idx}, step {global_step}."
                )
                break

            if max_grad_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), float(max_grad_norm))

            if amp_active:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            batch_n = int(targets.size(0))
            running_loss += loss_val * batch_n
            correct += int((logits.detach().argmax(dim=1) == targets).sum().item())
            total += batch_n
            global_step += 1

        train_loss = running_loss / float(max(total, 1)) if not non_finite else float("nan")
        train_acc = correct / float(max(total, 1)) if total > 0 else 0.0
        val_loss, val_acc = evaluate_classifier(model, val_loader, resolved_device, criterion=criterion)

        dead_relu_ratio = 0.0
        if capture_hooks and last_batch is not None:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            with LayerHookManager(model, capture_gradients=True) as hook_mgr:
                probe_x, probe_y = last_batch
                probe_logits = model(probe_x)
                probe_loss = criterion(probe_logits, probe_y)
                if torch.isfinite(probe_loss):
                    probe_loss.backward()
                hook_mgr.capture_weights()
                history.final_hook_report = hook_mgr.report
                relu_zeros = [
                    stat.zero_ratio
                    for name, stat in hook_mgr.report.activations.items()
                    if "relu" in name.lower()
                ]
                if relu_zeros:
                    dead_relu_ratio = float(np.mean(relu_zeros))
            optimizer.zero_grad(set_to_none=True)

        elapsed = time.perf_counter() - t0
        mean_gn = float(np.mean(grad_norms)) if grad_norms else 0.0
        max_gn = float(np.max(grad_norms)) if grad_norms else 0.0
        history.best_val_acc = max(history.best_val_acc, val_acc)

        metrics = EpochMetrics(
            epoch=epoch_idx,
            train_loss=train_loss,
            train_acc=train_acc,
            val_loss=val_loss,
            val_acc=val_acc,
            epoch_time_sec=elapsed,
            mean_grad_norm=mean_gn,
            max_grad_norm=max_gn,
            dead_relu_ratio=dead_relu_ratio,
            has_non_finite=non_finite,
        )
        history.epochs.append(metrics)

        if tb_writer is not None:
            tb_writer.add_scalar(f"{tb_prefix}/train_loss", train_loss, epoch_idx)
            tb_writer.add_scalar(f"{tb_prefix}/train_acc", train_acc, epoch_idx)
            tb_writer.add_scalar(f"{tb_prefix}/val_loss", val_loss, epoch_idx)
            tb_writer.add_scalar(f"{tb_prefix}/val_acc", val_acc, epoch_idx)
            tb_writer.add_scalar(f"{tb_prefix}/mean_grad_norm", mean_gn, epoch_idx)
            tb_writer.add_scalar(f"{tb_prefix}/dead_relu_ratio", dead_relu_ratio, epoch_idx)
            for name, param in model.named_parameters():
                arr = param.detach().cpu()
                if torch.isfinite(arr).all():
                    tb_writer.add_histogram(f"{tb_prefix}/weights/{name}", arr, epoch_idx)

        if non_finite:
            break

    return history


__all__ = [
    "CIFAR100_MEAN",
    "CIFAR100_STD",
    "CIFAR10AlbumentationsTransform",
    "CIFAR10_MEAN",
    "CIFAR10_STD",
    "COCO_80_TO_91_CATEGORY_IDS",
    "EpochMetrics",
    "IMAGENETTE_SYNSET_TO_IMAGENET_IDX",
    "IMAGENETTE_SYNSET_TO_LABEL",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "IMAGE_EXTENSIONS",
    "ImageToNormalizedTensor",
    "LocalCIFAR100Dataset",
    "LocalCIFAR10Dataset",
    "LocalCOCODetectionDataset",
    "LocalImagenetteDataset",
    "SmallDiagnosticCNN",
    "TrainingHistory",
    "build_dataloader",
    "build_small_diagnostic_cnn",
    "coco_detection_collate_fn",
    "detection_output_to_coco_eval_dict",
    "evaluate_classifier",
    "resolve_data_root",
    "seed_everything",
    "seed_worker",
    "train_diagnostic_cnn",
]
