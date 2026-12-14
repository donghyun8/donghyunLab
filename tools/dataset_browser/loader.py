"""Register local datasets in FiftyOne without duplicating raw files and attach model predictions."""

from __future__ import annotations

import json
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

from cvwb.config import WorkbenchConfig, load_config
from cvwb.env import already_imported_ml_libs, bootstrap

_BOOTSTRAPPED = False


def _ensure_env(profile: str | None = None) -> WorkbenchConfig:
    global _BOOTSTRAPPED
    if not _BOOTSTRAPPED and not already_imported_ml_libs():
        cfg = bootstrap(profile=profile, create_dirs=True)
        _BOOTSTRAPPED = True
        return cfg
    _BOOTSTRAPPED = True
    return load_config(profile=profile, apply_env=True, create_dirs=True)

IMAGENETTE_SYNSET_LABELS: dict[str, str] = {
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

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".webp"})


@dataclass(frozen=True)
class DatasetRegistrationResult:
    """Metadata returned after registering or reusing a FiftyOne dataset."""

    dataset_name: str
    source_key: str
    split: str
    num_samples: int
    reused_existing: bool
    source_dir: Path


def _import_fiftyone(profile: str | None = None) -> Any:
    _ensure_env(profile=profile)
    import fiftyone as fo

    return fo


def _resolve_paths(
    data_root: Path | str | None = None,
    cache_root: Path | str | None = None,
    profile: str | None = None,
) -> tuple[Path, Path]:
    cfg = _ensure_env(profile=profile)
    resolved_data = Path(data_root).expanduser().resolve() if data_root else cfg.paths.data_root
    resolved_cache = Path(cache_root).expanduser().resolve() if cache_root else cfg.paths.cache_root
    return resolved_data, resolved_cache


def _xyxy_to_fiftyone_bbox(
    box_xyxy: Sequence[float],
    img_width: int,
    img_height: int,
) -> list[float]:
    w = max(float(img_width), 1.0)
    h = max(float(img_height), 1.0)
    x1, y1, x2, y2 = (float(box_xyxy[0]), float(box_xyxy[1]), float(box_xyxy[2]), float(box_xyxy[3]))
    x1 = min(max(x1, 0.0), w)
    y1 = min(max(y1, 0.0), h)
    x2 = min(max(x2, x1), w)
    y2 = min(max(y2, y1), h)
    return [x1 / w, y1 / h, (x2 - x1) / w, (y2 - y1) / h]


def _coco_xywh_to_fiftyone_bbox(
    box_xywh: Sequence[float],
    img_width: int,
    img_height: int,
) -> list[float]:
    w = max(float(img_width), 1.0)
    h = max(float(img_height), 1.0)
    x, y, bw, bh = (float(box_xywh[0]), float(box_xywh[1]), float(box_xywh[2]), float(box_xywh[3]))
    x = min(max(x, 0.0), w)
    y = min(max(y, 0.0), h)
    bw = min(max(bw, 0.0), w - x)
    bh = min(max(bh, 0.0), h - y)
    return [x / w, y / h, bw / w, bh / h]


def parse_cifar10_records(
    data_root: Path | str,
    materialized_dir: Path | str,
    split: str = "test",
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Read local CIFAR-10 pickle batches and materialize PNGs into a cache directory."""
    batches_dir = Path(data_root).expanduser().resolve() / "cifar10" / "cifar-10-batches-py"
    if not batches_dir.is_dir():
        raise FileNotFoundError(
            f"CIFAR-10 directory not found: {batches_dir}. "
            "Run scripts/download_dataset.py cifar10 first."
        )

    meta_path = batches_dir / "batches.meta"
    with meta_path.open("rb") as handle:
        meta = pickle.load(handle, encoding="latin1")
    label_names: list[str] = [str(name) for name in meta["label_names"]]

    if split == "test":
        batch_files = [batches_dir / "test_batch"]
    elif split == "train":
        batch_files = [batches_dir / f"data_batch_{idx}" for idx in range(1, 6)]
    else:
        raise ValueError(f"Unsupported CIFAR-10 split {split!r}; expected 'train' or 'test'.")

    out_dir = (Path(materialized_dir).expanduser().resolve() / "cifar10" / split)
    out_dir.mkdir(parents=True, exist_ok=True)

    records: list[dict[str, Any]] = []
    global_idx = 0
    for batch_file in batch_files:
        if not batch_file.is_file():
            raise FileNotFoundError(f"Missing CIFAR-10 batch file: {batch_file}")
        with batch_file.open("rb") as handle:
            batch = pickle.load(handle, encoding="latin1")
        data = np.asarray(batch["data"], dtype=np.uint8)
        labels = batch["labels"]
        filenames = batch.get("filenames", [])

        for i in range(len(labels)):
            if max_samples is not None and len(records) >= max_samples:
                return records
            label_idx = int(labels[i])
            label_name = label_names[label_idx]
            orig_name = str(filenames[i]) if i < len(filenames) else f"{split}_{global_idx:05d}.png"
            stem = Path(orig_name).stem
            img_path = out_dir / f"{global_idx:05d}_{stem}.png"
            if not img_path.is_file():
                rgb = data[i].reshape(3, 32, 32).transpose(1, 2, 0)
                Image.fromarray(rgb, mode="RGB").save(img_path)

            records.append(
                {
                    "filepath": img_path,
                    "label": label_name,
                    "label_id": label_idx,
                    "split": split,
                    "original_filename": orig_name,
                }
            )
            global_idx += 1

    return records


def parse_imagenette_records(
    data_root: Path | str,
    split: str = "val",
    max_samples: int | None = None,
) -> list[dict[str, Any]]:
    """Index local Imagenette 320 images directly without duplicating image files."""
    split_dir = Path(data_root).expanduser().resolve() / "imagenette" / "imagenette2-320" / split
    if not split_dir.is_dir():
        raise FileNotFoundError(
            f"Imagenette split directory not found: {split_dir}. "
            "Run scripts/download_dataset.py imagenette_320 first."
        )

    records: list[dict[str, Any]] = []
    class_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir())
    for synset_dir in class_dirs:
        synset = synset_dir.name
        label = IMAGENETTE_SYNSET_LABELS.get(synset, synset)
        image_files = sorted(
            p for p in synset_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        for img_path in image_files:
            records.append(
                {
                    "filepath": img_path.resolve(),
                    "label": label,
                    "synset": synset,
                    "split": split,
                }
            )

    if max_samples is not None and len(records) > max_samples:
        step = max(len(records) / max_samples, 1.0)
        selected = [records[int(i * step)] for i in range(max_samples)]
        return selected
    return records


def parse_coco2017_val_records(
    data_root: Path | str,
    max_samples: int | None = None,
    classes: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Parse local COCO 2017 validation images and bounding box annotations."""
    coco_root = Path(data_root).expanduser().resolve() / "coco"
    images_dir = coco_root / "val2017"
    ann_path = coco_root / "annotations" / "instances_val2017.json"

    if not images_dir.is_dir():
        raise FileNotFoundError(
            f"COCO val2017 directory not found: {images_dir}. "
            "Run scripts/download_dataset.py coco2017 first."
        )
    if not ann_path.is_file():
        raise FileNotFoundError(
            f"COCO instances_val2017.json not found: {ann_path}. "
            "Run scripts/download_dataset.py coco2017 first."
        )

    with ann_path.open("r", encoding="utf-8") as handle:
        coco = json.load(handle)

    cat_id_to_name = {int(c["id"]): str(c["name"]) for c in coco.get("categories", [])}
    allowed_classes = {c.lower() for c in classes} if classes else None

    anns_by_image: dict[int, list[dict[str, Any]]] = {}
    for ann in coco.get("annotations", []):
        img_id = int(ann["image_id"])
        cat_name = cat_id_to_name.get(int(ann["category_id"]), str(ann["category_id"]))
        if allowed_classes is not None and cat_name.lower() not in allowed_classes:
            continue
        anns_by_image.setdefault(img_id, []).append(
            {
                "label": cat_name,
                "category_id": int(ann["category_id"]),
                "bbox_xywh": [float(v) for v in ann["bbox"]],
                "area": float(ann.get("area", 0.0)),
                "iscrowd": int(ann.get("iscrowd", 0)),
            }
        )

    records: list[dict[str, Any]] = []
    for img_info in sorted(coco.get("images", []), key=lambda item: int(item["id"])):
        img_id = int(img_info["id"])
        img_path = (images_dir / str(img_info["file_name"])).resolve()
        if not img_path.is_file():
            continue
        dets = anns_by_image.get(img_id, [])
        if allowed_classes is not None and not dets:
            continue

        width = int(img_info["width"])
        height = int(img_info["height"])
        fo_dets = [
            {
                "label": d["label"],
                "bounding_box": _coco_xywh_to_fiftyone_bbox(d["bbox_xywh"], width, height),
                "area": d["area"],
                "iscrowd": d["iscrowd"],
            }
            for d in dets
        ]
        records.append(
            {
                "filepath": img_path,
                "coco_id": img_id,
                "width": width,
                "height": height,
                "detections": fo_dets,
            }
        )
        if max_samples is not None and len(records) >= max_samples:
            break

    return records


def _get_or_create_dataset(
    fo: Any,
    dataset_name: str,
    overwrite: bool = False,
    persistent: bool = True,
) -> tuple[Any, bool]:
    if fo.dataset_exists(dataset_name):
        if not overwrite:
            return fo.load_dataset(dataset_name), True
        fo.delete_dataset(dataset_name)
    dataset = fo.Dataset(name=dataset_name, persistent=persistent)
    return dataset, False


def _exact_sample_count(dataset: Any) -> int:
    """Return exact sample count, avoiding stale WiredTiger estimated_document_count on Windows."""
    count_fn = getattr(dataset, "count", None)
    if callable(count_fn):
        try:
            return int(count_fn("id"))
        except Exception:  # noqa: BLE001
            pass
    return int(len(dataset))


def register_cifar10(
    dataset_name: str = "cvwb_cifar10_test",
    split: str = "test",
    max_samples: int | None = 500,
    overwrite: bool = False,
    persistent: bool = True,
    data_root: Path | str | None = None,
    cache_root: Path | str | None = None,
    profile: str | None = None,
) -> tuple[Any, DatasetRegistrationResult]:
    """Register local CIFAR-10 samples into FiftyOne without duplicating existing datasets."""
    resolved_data, resolved_cache = _resolve_paths(data_root, cache_root, profile)
    fo = _import_fiftyone(profile=profile)
    dataset, reused = _get_or_create_dataset(fo, dataset_name, overwrite=overwrite, persistent=persistent)
    source_dir = resolved_data / "cifar10" / "cifar-10-batches-py"

    if not reused:
        materialized_root = resolved_cache / "fiftyone" / "materialized"
        records = parse_cifar10_records(
            data_root=resolved_data,
            materialized_dir=materialized_root,
            split=split,
            max_samples=max_samples,
        )
        samples = []
        for rec in records:
            sample = fo.Sample(filepath=str(rec["filepath"]), tags=[split, "cifar10"])
            sample["ground_truth"] = fo.Classification(label=rec["label"])
            sample["label_id"] = rec["label_id"]
            sample["original_filename"] = rec["original_filename"]
            samples.append(sample)
        dataset.add_samples(samples)
        dataset.save()

    result = DatasetRegistrationResult(
        dataset_name=dataset_name,
        source_key="cifar10",
        split=split,
        num_samples=_exact_sample_count(dataset),
        reused_existing=reused,
        source_dir=source_dir,
    )
    return dataset, result


def register_imagenette(
    dataset_name: str = "cvwb_imagenette_val",
    split: str = "val",
    max_samples: int | None = None,
    overwrite: bool = False,
    persistent: bool = True,
    data_root: Path | str | None = None,
    profile: str | None = None,
) -> tuple[Any, DatasetRegistrationResult]:
    """Register local Imagenette 320 samples into FiftyOne referencing files in place."""
    resolved_data, _ = _resolve_paths(data_root, None, profile)
    fo = _import_fiftyone(profile=profile)
    dataset, reused = _get_or_create_dataset(fo, dataset_name, overwrite=overwrite, persistent=persistent)
    source_dir = resolved_data / "imagenette" / "imagenette2-320" / split

    if not reused:
        records = parse_imagenette_records(
            data_root=resolved_data,
            split=split,
            max_samples=max_samples,
        )
        samples = []
        for rec in records:
            sample = fo.Sample(filepath=str(rec["filepath"]), tags=[split, "imagenette_320"])
            sample["ground_truth"] = fo.Classification(label=rec["label"])
            sample["synset"] = rec["synset"]
            samples.append(sample)
        dataset.add_samples(samples)
        dataset.save()

    result = DatasetRegistrationResult(
        dataset_name=dataset_name,
        source_key="imagenette_320",
        split=split,
        num_samples=_exact_sample_count(dataset),
        reused_existing=reused,
        source_dir=source_dir,
    )
    return dataset, result


def register_coco2017_val(
    dataset_name: str = "cvwb_coco2017_val",
    max_samples: int | None = 500,
    classes: Sequence[str] | None = None,
    overwrite: bool = False,
    persistent: bool = True,
    data_root: Path | str | None = None,
    profile: str | None = None,
) -> tuple[Any, DatasetRegistrationResult]:
    """Register local COCO 2017 validation images and GT detections in FiftyOne."""
    resolved_data, _ = _resolve_paths(data_root, None, profile)
    fo = _import_fiftyone(profile=profile)
    dataset, reused = _get_or_create_dataset(fo, dataset_name, overwrite=overwrite, persistent=persistent)
    source_dir = resolved_data / "coco" / "val2017"

    if not reused:
        records = parse_coco2017_val_records(
            data_root=resolved_data,
            max_samples=max_samples,
            classes=classes,
        )
        samples = []
        for rec in records:
            sample = fo.Sample(filepath=str(rec["filepath"]), tags=["val2017", "coco2017"])
            sample["coco_id"] = rec["coco_id"]
            fo_dets = [
                fo.Detection(
                    label=d["label"],
                    bounding_box=d["bounding_box"],
                    area=d["area"],
                    iscrowd=d["iscrowd"],
                )
                for d in rec["detections"]
            ]
            sample["ground_truth"] = fo.Detections(detections=fo_dets)
            samples.append(sample)
        dataset.add_samples(samples)
        dataset.save()

    result = DatasetRegistrationResult(
        dataset_name=dataset_name,
        source_key="coco2017_val",
        split="val2017",
        num_samples=_exact_sample_count(dataset),
        reused_existing=reused,
        source_dir=source_dir,
    )
    return dataset, result


def _normalize_field_name(name: str, default_prefix: str = "pred_") -> str:
    clean = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name.strip())
    if not clean:
        raise ValueError("Prediction field name must not be empty.")
    if default_prefix and not clean.startswith(default_prefix):
        return f"{default_prefix}{clean}"
    return clean


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def attach_classification_predictions(
    dataset: Any,
    field_name: str,
    predictions: Mapping[str, Any],
    profile: str | None = None,
) -> int:
    """Attach Classification predictions keyed by sample filepath onto a FiftyOne dataset."""
    fo = _import_fiftyone(profile=profile)
    target_field = _normalize_field_name(field_name)
    normalized_map = {str(Path(k).resolve()): v for k, v in predictions.items()}

    updated = 0
    for sample in dataset:
        key = str(Path(sample.filepath).resolve())
        pred = normalized_map.get(key) or predictions.get(sample.filepath)
        if pred is None:
            continue

        if isinstance(pred, Mapping):
            label = str(pred["label"])
            confidence = float(pred.get("confidence", pred.get("score", 1.0)))
            logits = pred.get("logits")
        else:
            topk_labels = getattr(pred, "topk_labels", None)
            topk_scores = getattr(pred, "topk_scores", None)
            if topk_labels is not None and len(topk_labels) > 0:
                first_lbl = topk_labels[0]
                label = str(first_lbl[0] if isinstance(first_lbl, (list, tuple)) else first_lbl)
            else:
                topk_idx = _to_numpy(getattr(pred, "topk_indices")).reshape(-1)
                label = str(int(topk_idx[0]))
            scores_arr = _to_numpy(topk_scores).reshape(-1) if topk_scores is not None else np.array([1.0])
            confidence = float(scores_arr[0])
            logits = None

        cls_kwargs: dict[str, Any] = {"label": label, "confidence": confidence}
        if logits is not None:
            cls_kwargs["logits"] = [float(v) for v in _to_numpy(logits).reshape(-1)]
        sample[target_field] = fo.Classification(**cls_kwargs)
        sample.save()
        updated += 1

    return updated


def attach_detection_predictions(
    dataset: Any,
    field_name: str,
    predictions: Mapping[str, Any],
    score_threshold: float = 0.0,
    profile: str | None = None,
) -> int:
    """Attach Detection predictions keyed by sample filepath onto a FiftyOne dataset."""
    fo = _import_fiftyone(profile=profile)
    target_field = _normalize_field_name(field_name)
    normalized_map = {str(Path(k).resolve()): v for k, v in predictions.items()}

    updated = 0
    for sample in dataset:
        key = str(Path(sample.filepath).resolve())
        pred = normalized_map.get(key) or predictions.get(sample.filepath)
        if pred is None:
            continue

        with Image.open(sample.filepath) as img:
            width, height = img.size

        if isinstance(pred, Mapping):
            boxes = _to_numpy(pred.get("boxes_xyxy", np.zeros((0, 4)))).reshape(-1, 4)
            scores = _to_numpy(pred.get("scores", np.zeros((0,)))).reshape(-1)
            labels = pred.get("label_names") or pred.get("labels") or []
        else:
            boxes = _to_numpy(getattr(pred, "boxes_xyxy", np.zeros((0, 4)))).reshape(-1, 4)
            scores = _to_numpy(getattr(pred, "scores", np.zeros((0,)))).reshape(-1)
            labels = getattr(pred, "label_names", None)
            if labels is None or len(labels) == 0:
                labels = [str(int(v)) for v in _to_numpy(getattr(pred, "labels", [])).reshape(-1)]

        fo_dets = []
        for idx in range(len(boxes)):
            score = float(scores[idx]) if idx < len(scores) else 1.0
            if score < score_threshold:
                continue
            label = str(labels[idx]) if idx < len(labels) else "object"
            bbox = _xyxy_to_fiftyone_bbox(boxes[idx], width, height)
            fo_dets.append(fo.Detection(label=label, bounding_box=bbox, confidence=score))

        sample[target_field] = fo.Detections(detections=fo_dets)
        sample.save()
        updated += 1

    return updated


def attach_model_predictions(
    dataset: Any,
    adapter: Any,
    field_name: str | None = None,
    score_threshold: float = 0.25,
    topk: int = 5,
    max_samples: int | None = None,
    profile: str | None = None,
) -> int:
    """Run a BaseModelAdapter across a FiftyOne dataset and attach GT-comparable predictions."""
    spec = getattr(adapter, "spec", None)
    model_name = getattr(spec, "name", type(adapter).__name__)
    task = str(getattr(spec, "task", "classification")).lower()
    target_field = _normalize_field_name(field_name or model_name)

    predictions: dict[str, Any] = {}
    view = dataset.take(max_samples) if max_samples is not None else dataset
    for sample in view:
        with Image.open(sample.filepath) as img:
            rgb = img.convert("RGB")
            output = adapter.predict([rgb], score_threshold=score_threshold, topk=topk)
        if isinstance(output, (list, tuple)) and len(output) > 0:
            output = output[0]
        predictions[str(Path(sample.filepath).resolve())] = output

    if task == "detection":
        return attach_detection_predictions(
            dataset=dataset,
            field_name=target_field,
            predictions=predictions,
            score_threshold=score_threshold,
            profile=profile,
        )
    return attach_classification_predictions(
        dataset=dataset,
        field_name=target_field,
        predictions=predictions,
        profile=profile,
    )


def list_registered_datasets(profile: str | None = None) -> list[str]:
    """Return sorted FiftyOne dataset names stored in the project database."""
    fo = _import_fiftyone(profile=profile)
    return sorted(fo.list_datasets())


def launch_fiftyone_app(
    dataset: Any,
    port: int = 5151,
    address: str = "127.0.0.1",
    remote: bool = False,
    wait: bool = True,
    profile: str | None = None,
) -> Any:
    """Launch the FiftyOne App bound to the given dataset."""
    fo = _import_fiftyone(profile=profile)
    session = fo.launch_app(dataset, port=int(port), address=address, remote=remote)
    if wait:
        session.wait()
    return session


class DatasetBrowserLoader:
    """High-level facade for registering local workbench datasets in FiftyOne."""

    def __init__(
        self,
        data_root: Path | str | None = None,
        cache_root: Path | str | None = None,
        profile: str | None = None,
    ) -> None:
        self.data_root, self.cache_root = _resolve_paths(data_root, cache_root, profile)
        self.profile = profile

    def register(
        self,
        dataset_key: str,
        dataset_name: str | None = None,
        split: str | None = None,
        max_samples: int | None = None,
        classes: Sequence[str] | None = None,
        overwrite: bool = False,
        persistent: bool = True,
    ) -> tuple[Any, DatasetRegistrationResult]:
        key = dataset_key.strip().lower()
        if key == "cifar10":
            resolved_split = split or "test"
            name = dataset_name or f"cvwb_cifar10_{resolved_split}"
            return register_cifar10(
                dataset_name=name,
                split=resolved_split,
                max_samples=max_samples if max_samples is not None else 500,
                overwrite=overwrite,
                persistent=persistent,
                data_root=self.data_root,
                cache_root=self.cache_root,
                profile=self.profile,
            )
        if key in ("imagenette", "imagenette_320"):
            resolved_split = split or "val"
            name = dataset_name or f"cvwb_imagenette_{resolved_split}"
            return register_imagenette(
                dataset_name=name,
                split=resolved_split,
                max_samples=max_samples,
                overwrite=overwrite,
                persistent=persistent,
                data_root=self.data_root,
                profile=self.profile,
            )
        if key in ("coco", "coco2017", "coco2017_val"):
            name = dataset_name or "cvwb_coco2017_val"
            return register_coco2017_val(
                dataset_name=name,
                max_samples=max_samples if max_samples is not None else 500,
                classes=classes,
                overwrite=overwrite,
                persistent=persistent,
                data_root=self.data_root,
                profile=self.profile,
            )
        raise ValueError(
            f"Unsupported dataset key {dataset_key!r}. "
            "Supported keys: 'cifar10', 'imagenette_320', 'coco2017_val'."
        )
