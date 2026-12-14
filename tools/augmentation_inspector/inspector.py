"""Albumentations pre/post image, synchronized bounding box, and mask comparison inspector."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class AugmentationBoxStats:
    """Bounding box preservation, clipping, and area retention statistics for one sample."""

    num_original: int
    num_after: int
    num_dropped: int
    num_clipped: int
    mean_area_ratio: float
    min_area_ratio: float
    area_ratios: tuple[float, ...]
    dropped_indices: tuple[int, ...]


@dataclass(frozen=True)
class AugmentationSampleResult:
    """Single augmented image with synchronized bounding boxes, labels, optional mask, and stats."""

    seed: int
    image: np.ndarray
    bboxes: tuple[tuple[float, float, float, float], ...]
    labels: tuple[Any, ...]
    mask: np.ndarray | None
    stats: AugmentationBoxStats


def _to_xyxy(
    box: Sequence[float],
    img_w: int,
    img_h: int,
    bbox_format: str,
) -> tuple[float, float, float, float]:
    fmt = bbox_format.lower().strip()
    b0, b1, b2, b3 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
    if fmt == "pascal_voc":
        return (b0, b1, b2, b3)
    if fmt == "coco":
        return (b0, b1, b0 + b2, b1 + b3)
    if fmt == "yolo":
        cx, cy, bw, bh = b0 * img_w, b1 * img_h, b2 * img_w, b3 * img_h
        return (cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0)
    if fmt == "albumentations":
        return (b0 * img_w, b1 * img_h, b2 * img_w, b3 * img_h)
    raise ValueError(
        f"Unsupported bbox_format {bbox_format!r}; expected 'pascal_voc', 'coco', 'yolo', or 'albumentations'."
    )


def _box_area(xyxy: tuple[float, float, float, float]) -> float:
    return max(0.0, xyxy[2] - xyxy[0]) * max(0.0, xyxy[3] - xyxy[1])


def _touches_boundary(
    xyxy: tuple[float, float, float, float],
    img_w: int,
    img_h: int,
    tol_px: float = 1.5,
) -> bool:
    x1, y1, x2, y2 = xyxy
    return x1 <= tol_px or y1 <= tol_px or x2 >= (img_w - tol_px) or y2 >= (img_h - tol_px)


def _extract_label_fields(transform: Any) -> list[str]:
    processors = getattr(transform, "processors", None)
    if isinstance(processors, Mapping) and "bboxes" in processors:
        params = getattr(processors["bboxes"], "params", None)
        fields = getattr(params, "label_fields", None)
        if fields:
            return [str(f) for f in fields]
    return []


def build_inspection_pipeline(
    transforms: Sequence[Any],
    bbox_format: str = "pascal_voc",
    min_visibility: float = 0.1,
    min_area: float = 0.0,
    label_field: str = "labels",
) -> Any:
    """Wrap Albumentations transforms in a Compose with synchronized BboxParams."""
    import albumentations as A

    return A.Compose(
        list(transforms),
        bbox_params=A.BboxParams(
            format=bbox_format,
            label_fields=[label_field],
            min_visibility=float(min_visibility),
            min_area=float(min_area),
        ),
    )


def inspect_augmentation(
    image_rgb: Any,
    transform: Any,
    bboxes: Sequence[Sequence[float]] | None = None,
    labels: Sequence[Any] | None = None,
    mask: Any | None = None,
    bbox_format: str = "pascal_voc",
    num_samples: int = 4,
    base_seed: int = 42,
) -> list[AugmentationSampleResult]:
    """Run an Albumentations pipeline multiple times and collect box clipping/dropping statistics."""
    img = np.asarray(image_rgb)
    if img.ndim != 3:
        raise ValueError(f"Expected HxWxC RGB image, got shape {img.shape}")
    orig_h, orig_w = int(img.shape[0]), int(img.shape[1])
    orig_img_area = float(max(orig_h * orig_w, 1))

    orig_bboxes = [tuple(float(v) for v in b) for b in (bboxes or [])]
    orig_labels = list(labels) if labels is not None else list(range(len(orig_bboxes)))
    if len(orig_labels) != len(orig_bboxes):
        raise ValueError(
            f"Length mismatch: got {len(orig_bboxes)} bboxes and {len(orig_labels)} labels."
        )
    orig_xyxy = [_to_xyxy(b, orig_w, orig_h, bbox_format) for b in orig_bboxes]
    orig_rel_areas = [_box_area(b) / orig_img_area for b in orig_xyxy]

    mask_arr = np.asarray(mask) if mask is not None else None
    label_fields = _extract_label_fields(transform)
    has_bbox_processor = bool(
        isinstance(getattr(transform, "processors", None), Mapping)
        and "bboxes" in transform.processors
    )
    if orig_bboxes and not has_bbox_processor:
        raise ValueError(
            "bboxes were provided, but the Albumentations transform has no BboxParams configured. "
            "Use build_inspection_pipeline() or pass A.Compose(..., bbox_params=A.BboxParams(...))."
        )

    results: list[AugmentationSampleResult] = []
    for idx in range(int(num_samples)):
        seed = int(base_seed) + idx
        random.seed(seed)
        np.random.seed(seed)
        if hasattr(transform, "set_random_seed"):
            transform.set_random_seed(seed)

        kwargs: dict[str, Any] = {"image": img}
        if mask_arr is not None:
            kwargs["mask"] = mask_arr
        if has_bbox_processor:
            kwargs["bboxes"] = orig_bboxes
            primary_field = label_fields[0] if label_fields else "labels"
            kwargs[primary_field] = list(range(len(orig_bboxes)))
            for extra_field in label_fields[1:]:
                kwargs[extra_field] = list(orig_labels)

        out = transform(**kwargs)
        aug_img = np.asarray(out["image"])
        aug_h, aug_w = int(aug_img.shape[0]), int(aug_img.shape[1])
        aug_img_area = float(max(aug_h * aug_w, 1))
        aug_mask = np.asarray(out["mask"]) if (mask_arr is not None and "mask" in out) else None

        aug_bboxes = tuple(tuple(float(v) for v in b) for b in out.get("bboxes", []))
        if has_bbox_processor:
            primary_field = label_fields[0] if label_fields else "labels"
            kept_indices = [int(i) for i in out.get(primary_field, range(len(aug_bboxes)))]
        else:
            kept_indices = []

        kept_set = set(kept_indices)
        dropped_indices = tuple(i for i in range(len(orig_bboxes)) if i not in kept_set)
        kept_labels = tuple(orig_labels[i] if 0 <= i < len(orig_labels) else i for i in kept_indices)

        area_ratios: list[float] = []
        clipped_count = 0
        for aug_box, orig_i in zip(aug_bboxes, kept_indices):
            aug_xyxy = _to_xyxy(aug_box, aug_w, aug_h, bbox_format)
            aug_rel_area = _box_area(aug_xyxy) / aug_img_area
            base_rel = orig_rel_areas[orig_i] if orig_i < len(orig_rel_areas) else 0.0
            ratio = float(aug_rel_area / base_rel) if base_rel > 1e-12 else 1.0
            area_ratios.append(ratio)

            orig_touched = _touches_boundary(orig_xyxy[orig_i], orig_w, orig_h)
            aug_touched = _touches_boundary(aug_xyxy, aug_w, aug_h)
            if (aug_touched and not orig_touched) or ratio < 0.9:
                clipped_count += 1

        stats = AugmentationBoxStats(
            num_original=len(orig_bboxes),
            num_after=len(aug_bboxes),
            num_dropped=len(dropped_indices),
            num_clipped=clipped_count,
            mean_area_ratio=float(np.mean(area_ratios)) if area_ratios else 0.0,
            min_area_ratio=float(np.min(area_ratios)) if area_ratios else 0.0,
            area_ratios=tuple(area_ratios),
            dropped_indices=dropped_indices,
        )
        results.append(
            AugmentationSampleResult(
                seed=seed,
                image=aug_img,
                bboxes=aug_bboxes,
                labels=kept_labels,
                mask=aug_mask,
                stats=stats,
            )
        )

    return results


def summarize_augmentation_stats(results: Sequence[AugmentationSampleResult]) -> dict[str, Any]:
    """Aggregate dropped, clipped, and relative area statistics across augmented samples."""
    if not results:
        return {
            "num_samples": 0,
            "total_original_boxes": 0,
            "total_kept_boxes": 0,
            "total_dropped_boxes": 0,
            "total_clipped_boxes": 0,
            "drop_rate": 0.0,
            "clip_rate": 0.0,
            "mean_area_ratio": 0.0,
        }

    total_orig = sum(r.stats.num_original for r in results)
    total_kept = sum(r.stats.num_after for r in results)
    total_dropped = sum(r.stats.num_dropped for r in results)
    total_clipped = sum(r.stats.num_clipped for r in results)
    all_ratios = [ratio for r in results for ratio in r.stats.area_ratios]

    return {
        "num_samples": len(results),
        "total_original_boxes": int(total_orig),
        "total_kept_boxes": int(total_kept),
        "total_dropped_boxes": int(total_dropped),
        "total_clipped_boxes": int(total_clipped),
        "drop_rate": float(total_dropped / total_orig) if total_orig > 0 else 0.0,
        "clip_rate": float(total_clipped / total_kept) if total_kept > 0 else 0.0,
        "mean_area_ratio": float(np.mean(all_ratios)) if all_ratios else 0.0,
    }


def _draw_image_with_boxes_and_mask(
    ax: Any,
    image: np.ndarray,
    bboxes: Sequence[Sequence[float]],
    labels: Sequence[Any],
    mask: np.ndarray | None,
    bbox_format: str,
    label_names: Mapping[Any, str] | Sequence[str] | None,
    title: str,
) -> None:
    from matplotlib.patches import Rectangle

    rgb = np.asarray(image)
    if rgb.dtype != np.uint8:
        rgb_f = rgb.astype(np.float32)
        if rgb_f.max() <= 1.0:
            rgb_f *= 255.0
        rgb = np.clip(rgb_f, 0.0, 255.0).astype(np.uint8)

    img_h, img_w = int(rgb.shape[0]), int(rgb.shape[1])
    display = rgb.copy()
    if mask is not None:
        m = np.asarray(mask)
        fg = m > 0
        if fg.shape[:2] == (img_h, img_w):
            tint = np.array([56, 189, 248], dtype=np.float32)
            display_f = display.astype(np.float32)
            display_f[fg] = 0.6 * display_f[fg] + 0.4 * tint
            display = np.clip(display_f, 0.0, 255.0).astype(np.uint8)

    ax.imshow(display)
    for box, lbl in zip(bboxes, labels):
        x1, y1, x2, y2 = _to_xyxy(box, img_w, img_h, bbox_format)
        rect = Rectangle(
            (x1, y1),
            max(x2 - x1, 1.0),
            max(y2 - y1, 1.0),
            linewidth=1.6,
            edgecolor="#22c55e",
            facecolor="none",
        )
        ax.add_patch(rect)
        if isinstance(label_names, Mapping):
            text = str(label_names.get(lbl, lbl))
        elif isinstance(label_names, Sequence) and isinstance(lbl, int) and 0 <= lbl < len(label_names):
            text = str(label_names[lbl])
        else:
            text = str(lbl)
        ax.text(
            x1,
            max(y1 - 3.0, 2.0),
            text,
            fontsize=7,
            color="white",
            bbox={"facecolor": "#15803d", "alpha": 0.75, "pad": 1.0, "edgecolor": "none"},
        )

    ax.set_title(title, fontsize=8.5)
    ax.set_xticks([])
    ax.set_yticks([])


def plot_augmentation_comparison(
    original_image: Any,
    results: Sequence[AugmentationSampleResult],
    original_bboxes: Sequence[Sequence[float]] | None = None,
    original_labels: Sequence[Any] | None = None,
    original_mask: Any | None = None,
    bbox_format: str = "pascal_voc",
    label_names: Mapping[Any, str] | Sequence[str] | None = None,
    ncols: int = 3,
    title: str = "Albumentations Pre/Post Comparison",
    save_path: Path | str | None = None,
) -> Any:
    """Render Original image alongside augmented variants with synchronized boxes, masks, and stats."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    orig_boxes = list(original_bboxes or [])
    orig_lbls = list(original_labels) if original_labels is not None else list(range(len(orig_boxes)))
    total_panels = 1 + len(results)
    cols = max(1, min(int(ncols), total_panels))
    rows = int(np.ceil(total_panels / cols))

    fig = Figure(figsize=(cols * 4.0, rows * 3.8 + 0.6), dpi=120)
    FigureCanvasAgg(fig)

    ax0 = fig.add_subplot(rows, cols, 1)
    _draw_image_with_boxes_and_mask(
        ax=ax0,
        image=np.asarray(original_image),
        bboxes=orig_boxes,
        labels=orig_lbls,
        mask=np.asarray(original_mask) if original_mask is not None else None,
        bbox_format=bbox_format,
        label_names=label_names,
        title=f"Original (boxes={len(orig_boxes)})",
    )

    for idx, res in enumerate(results, start=2):
        ax = fig.add_subplot(rows, cols, idx)
        subtitle = (
            f"Seed {res.seed} | kept={res.stats.num_after}/{res.stats.num_original}, "
            f"drop={res.stats.num_dropped}, clip={res.stats.num_clipped}"
        )
        _draw_image_with_boxes_and_mask(
            ax=ax,
            image=res.image,
            bboxes=res.bboxes,
            labels=res.labels,
            mask=res.mask,
            bbox_format=bbox_format,
            label_names=label_names,
            title=subtitle,
        )

    summary = summarize_augmentation_stats(results)
    fig.suptitle(
        f"{title} (drop_rate={summary['drop_rate']*100:.1f}%, clip_rate={summary['clip_rate']*100:.1f}%)",
        fontsize=10.5,
    )
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig
