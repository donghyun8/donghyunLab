"""Detector Backbone/Neck(FPN)/Head feature extraction and Pre-NMS vs Post-NMS comparison."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class DetectorStages:
    """Intermediate spatial activation summaries across Backbone, Neck, and Head stages."""

    architecture: str
    backbone: dict[str, np.ndarray]
    neck: dict[str, np.ndarray]
    head: dict[str, np.ndarray]
    shapes: dict[str, tuple[int, ...]]


@dataclass(frozen=True)
class NMSComparisonResult:
    """Comparison between raw Pre-NMS candidate boxes and Post-NMS detections."""

    architecture: str
    pre_nms_boxes_xyxy: np.ndarray
    pre_nms_scores: np.ndarray
    pre_nms_labels: np.ndarray
    post_nms_boxes_xyxy: np.ndarray
    post_nms_scores: np.ndarray
    post_nms_labels: np.ndarray
    score_threshold: float
    iou_threshold: float
    num_pre_nms: int
    num_post_nms: int
    suppression_ratio: float
    sweep_stats: tuple[dict[str, Any], ...]
    note: str = ""


def _unwrap_module(model_or_adapter: Any) -> Any:
    if hasattr(model_or_adapter, "nn_module"):
        return model_or_adapter.nn_module
    return model_or_adapter


def _detect_architecture(model_or_adapter: Any) -> str:
    spec = getattr(model_or_adapter, "spec", None)
    if spec is not None:
        lib = str(getattr(spec, "library", "")).lower()
        name = str(getattr(spec, "name", "")).lower()
        if lib == "ultralytics" or "yolo" in name:
            return "yolo"
        if lib == "huggingface" or "detr" in name:
            return "detr"
        if "fasterrcnn" in name or "rcnn" in name:
            return "faster_rcnn"

    module = _unwrap_module(model_or_adapter)
    cls_name = type(module).__name__.lower()
    if hasattr(module, "rpn") and hasattr(module, "roi_heads") and hasattr(module, "backbone"):
        return "faster_rcnn"
    if "detr" in cls_name or (hasattr(module, "class_labels_classifier") and hasattr(module, "bbox_predictor")):
        return "detr"
    if "detectionmodel" in cls_name or (hasattr(module, "model") and hasattr(module, "stride") and hasattr(module, "names")):
        return "yolo"
    return "generic"


def _tensor_to_spatial_map(tensor: Any) -> np.ndarray | None:
    import torch

    if not isinstance(tensor, torch.Tensor):
        return None
    if tensor.dtype == torch.bool:
        return None
    detached = tensor.detach().cpu().float()
    if detached.ndim == 4:
        return detached[0].abs().mean(dim=0).numpy()
    if detached.ndim == 3:
        return detached[0].abs().numpy()
    return None


def _collect_tensor_maps(
    prefix: str,
    obj: Any,
    target_dict: dict[str, np.ndarray],
    shapes: dict[str, tuple[int, ...]],
    _depth: int = 0,
    _max_depth: int = 6,
) -> None:
    import torch

    if _depth > _max_depth or obj is None:
        return
    if isinstance(obj, torch.Tensor):
        shapes[prefix] = tuple(int(d) for d in obj.shape)
        smap = _tensor_to_spatial_map(obj)
        if smap is not None:
            target_dict[prefix] = smap
    elif isinstance(obj, Mapping):
        for key, val in obj.items():
            _collect_tensor_maps(
                f"{prefix}.{key}",
                val,
                target_dict,
                shapes,
                _depth=_depth + 1,
                _max_depth=_max_depth,
            )
    elif isinstance(obj, (tuple, list)):
        for idx, val in enumerate(obj):
            _collect_tensor_maps(
                f"{prefix}[{idx}]",
                val,
                target_dict,
                shapes,
                _depth=_depth + 1,
                _max_depth=_max_depth,
            )


def _prepare_detector_input(model_or_adapter: Any, image: Any, device: str) -> Any:
    import torch

    if hasattr(model_or_adapter, "preprocess") and not isinstance(image, torch.Tensor):
        return model_or_adapter.preprocess([image])
    if isinstance(image, torch.Tensor):
        return image.to(device)
    arr = np.asarray(image, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        if arr.max() > 1.0:
            arr = arr / 255.0
        arr = np.transpose(arr, (2, 0, 1))
        return torch.from_numpy(arr).unsqueeze(0).to(device)
    raise ValueError(f"Unsupported detector image input of type {type(image).__name__}")


def _forward_module_for_arch(module: Any, arch: str, prepared: Any) -> Any:
    import torch

    if isinstance(prepared, Mapping):
        return module(**prepared)
    if arch == "faster_rcnn":
        if isinstance(prepared, torch.Tensor) and prepared.ndim == 4:
            return module([prepared[i] for i in range(prepared.shape[0])])
        return module(prepared)
    if arch == "detr" and isinstance(prepared, torch.Tensor):
        return module(pixel_values=prepared)
    return module(prepared)


def extract_detector_stage_features(
    model_or_adapter: Any,
    image: Any,
    device: str | None = None,
) -> DetectorStages:
    """Extract Backbone, Neck (FPN/Encoder), and Head intermediate features from a detector."""
    import torch

    module = _unwrap_module(model_or_adapter)
    arch = _detect_architecture(model_or_adapter)

    if device is None:
        first_param = next(module.parameters(), None)
        resolved_device = str(first_param.device) if first_param is not None else "cpu"
    else:
        resolved_device = str(device)

    backbone_maps: dict[str, np.ndarray] = {}
    neck_maps: dict[str, np.ndarray] = {}
    head_maps: dict[str, np.ndarray] = {}
    shapes: dict[str, tuple[int, ...]] = {}
    handles: list[Any] = []

    def _register(mod: Any, name: str, bucket: dict[str, np.ndarray]) -> None:
        def _hook(_m: Any, _inp: Any, out: Any) -> None:
            _collect_tensor_maps(name, out, bucket, shapes)

        handles.append(mod.register_forward_hook(_hook))

    if arch == "faster_rcnn":
        if hasattr(module.backbone, "body"):
            _register(module.backbone.body, "backbone.body", backbone_maps)
        if hasattr(module.backbone, "fpn"):
            _register(module.backbone.fpn, "neck.fpn", neck_maps)
        if hasattr(module, "rpn") and hasattr(module.rpn, "head"):
            _register(module.rpn.head, "head.rpn", head_maps)
        if hasattr(module, "roi_heads") and hasattr(module.roi_heads, "box_predictor"):
            _register(module.roi_heads.box_predictor, "head.roi_predictor", head_maps)
    elif arch == "yolo" and hasattr(module, "model") and isinstance(module.model, torch.nn.Sequential):
        layers = list(module.model)
        neck_start = next(
            (i for i, m in enumerate(layers) if "upsample" in type(m).__name__.lower()),
            max(1, len(layers) // 2),
        )
        head_idx = len(layers) - 1
        for i, layer in enumerate(layers):
            lname = f"layer_{i}_{type(layer).__name__}"
            if i == head_idx:
                _register(layer, f"head.{lname}", head_maps)
            elif i >= neck_start:
                _register(layer, f"neck.{lname}", neck_maps)
            elif i in (0, max(1, neck_start // 2), neck_start - 1):
                _register(layer, f"backbone.{lname}", backbone_maps)
    elif arch == "detr":
        inner = getattr(module, "model", module)
        if hasattr(inner, "backbone"):
            _register(inner.backbone, "backbone.cnn", backbone_maps)
        if hasattr(inner, "encoder"):
            _register(inner.encoder, "neck.encoder", neck_maps)
        if hasattr(inner, "decoder"):
            _register(inner.decoder, "head.decoder", head_maps)
    else:
        for name, mod in module.named_modules():
            if not name:
                continue
            low = name.lower()
            if "backbone" in low and len(backbone_maps) < 4:
                _register(mod, name, backbone_maps)
            elif any(k in low for k in ("fpn", "neck", "encoder")) and len(neck_maps) < 4:
                _register(mod, name, neck_maps)
            elif any(k in low for k in ("head", "detect", "rpn", "roi", "decoder")) and len(head_maps) < 4:
                _register(mod, name, head_maps)

    was_training = bool(getattr(module, "training", False))
    module.eval()
    try:
        prepared = _prepare_detector_input(model_or_adapter, image, resolved_device)
        with torch.no_grad():
            _ = _forward_module_for_arch(module, arch, prepared)
    finally:
        for handle in handles:
            handle.remove()
        module.train(was_training)

    return DetectorStages(
        architecture=arch,
        backbone=backbone_maps,
        neck=neck_maps,
        head=head_maps,
        shapes=shapes,
    )


def run_nms_comparison_from_candidates(
    boxes_xyxy: Any,
    scores: Any,
    labels: Any,
    score_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    pre_nms_score_floor: float = 0.05,
    max_pre_nms: int = 500,
    sweep_score_thresholds: Sequence[float] = (0.1, 0.25, 0.5),
    sweep_iou_thresholds: Sequence[float] = (0.3, 0.5, 0.7),
    architecture: str = "generic",
    note: str = "",
) -> NMSComparisonResult:
    """Compare raw Pre-NMS candidate boxes against torchvision batched_nms Post-NMS detections."""
    import torch
    from torchvision.ops import batched_nms

    boxes_np = np.asarray(boxes_xyxy, dtype=np.float32).reshape(-1, 4)
    scores_np = np.asarray(scores, dtype=np.float32).reshape(-1)
    labels_np = np.asarray(labels, dtype=np.int64).reshape(-1)

    valid_mask = scores_np >= float(pre_nms_score_floor)
    boxes_np = boxes_np[valid_mask]
    scores_np = scores_np[valid_mask]
    labels_np = labels_np[valid_mask]

    if len(scores_np) > int(max_pre_nms):
        order = np.argsort(-scores_np)[: int(max_pre_nms)]
        boxes_np = boxes_np[order]
        scores_np = scores_np[order]
        labels_np = labels_np[order]

    boxes_t = torch.from_numpy(boxes_np)
    scores_t = torch.from_numpy(scores_np)
    labels_t = torch.from_numpy(labels_np)

    def _apply_filter(s_thr: float, i_thr: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        keep_score = scores_t >= float(s_thr)
        if not bool(keep_score.any()):
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0,), dtype=np.int64),
            )
        b_f = boxes_t[keep_score]
        s_f = scores_t[keep_score]
        l_f = labels_t[keep_score]
        keep_nms = batched_nms(b_f, s_f, l_f, float(i_thr))
        return (
            b_f[keep_nms].numpy(),
            s_f[keep_nms].numpy(),
            l_f[keep_nms].numpy(),
        )

    post_boxes, post_scores, post_labels = _apply_filter(score_threshold, iou_threshold)
    num_pre = int(len(boxes_np))
    num_post = int(len(post_boxes))
    suppression_ratio = float(1.0 - (num_post / num_pre)) if num_pre > 0 else 0.0

    sweep: list[dict[str, Any]] = []
    for s_thr in sweep_score_thresholds:
        for i_thr in sweep_iou_thresholds:
            pb, _, _ = _apply_filter(float(s_thr), float(i_thr))
            sweep.append(
                {
                    "score_threshold": float(s_thr),
                    "iou_threshold": float(i_thr),
                    "num_pre_nms": num_pre,
                    "num_post_nms": int(len(pb)),
                    "suppression_ratio": float(1.0 - (len(pb) / num_pre)) if num_pre > 0 else 0.0,
                }
            )

    return NMSComparisonResult(
        architecture=architecture,
        pre_nms_boxes_xyxy=boxes_np,
        pre_nms_scores=scores_np,
        pre_nms_labels=labels_np,
        post_nms_boxes_xyxy=post_boxes,
        post_nms_scores=post_scores,
        post_nms_labels=post_labels,
        score_threshold=float(score_threshold),
        iou_threshold=float(iou_threshold),
        num_pre_nms=num_pre,
        num_post_nms=num_post,
        suppression_ratio=suppression_ratio,
        sweep_stats=tuple(sweep),
        note=note,
    )


def _extract_image_hw(image: Any) -> tuple[int, int]:
    if hasattr(image, "size") and isinstance(image.size, tuple) and len(image.size) == 2:
        w, h = image.size
        return (int(h), int(w))
    arr = np.asarray(image)
    if arr.ndim == 3:
        if arr.shape[0] in (1, 3) and arr.shape[2] not in (1, 3):
            return (int(arr.shape[1]), int(arr.shape[2]))
        return (int(arr.shape[0]), int(arr.shape[1]))
    if arr.ndim == 4:
        return (int(arr.shape[2]), int(arr.shape[3]))
    return (640, 640)


def _capture_faster_rcnn_pre_nms(
    module: Any,
    prepared: Any,
    orig_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch
    import torch.nn.functional as F

    rpn_proposals: list[Any] = []
    predictor_out: list[tuple[Any, Any]] = []
    transformed_sizes: list[tuple[int, int]] = []

    def _transform_hook(_m: Any, _inp: Any, out: Any) -> None:
        images_list = out[0]
        if hasattr(images_list, "image_sizes") and images_list.image_sizes:
            transformed_sizes.append(tuple(int(v) for v in images_list.image_sizes[0]))

    def _rpn_hook(_m: Any, _inp: Any, out: Any) -> None:
        props = out[0]
        if props:
            rpn_proposals.append(props[0].detach())

    def _pred_hook(_m: Any, _inp: Any, out: Any) -> None:
        predictor_out.append((out[0].detach(), out[1].detach()))

    handles = [
        module.transform.register_forward_hook(_transform_hook),
        module.rpn.register_forward_hook(_rpn_hook),
        module.roi_heads.box_predictor.register_forward_hook(_pred_hook),
    ]
    try:
        with torch.no_grad():
            _ = _forward_module_for_arch(module, "faster_rcnn", prepared)
    finally:
        for h in handles:
            h.remove()

    if not rpn_proposals or not predictor_out:
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )

    proposals = rpn_proposals[0]
    class_logits, box_regression = predictor_out[0]
    decoded = module.roi_heads.box_coder.decode(box_regression, [proposals])
    probs = F.softmax(class_logits, dim=-1)

    num_boxes, num_classes = probs.shape
    boxes_fg = decoded[:, 1:, :].reshape(-1, 4)
    scores_fg = probs[:, 1:].reshape(-1)
    labels_fg = torch.arange(1, num_classes, device=probs.device).view(1, -1).expand(num_boxes, -1).reshape(-1)

    boxes_np = boxes_fg.detach().cpu().float().numpy()
    if transformed_sizes:
        th, tw = transformed_sizes[0]
        oh, ow = orig_hw
        boxes_np[:, [0, 2]] = np.clip(boxes_np[:, [0, 2]], 0.0, float(tw))
        boxes_np[:, [1, 3]] = np.clip(boxes_np[:, [1, 3]], 0.0, float(th))
        scale_x = float(ow) / max(float(tw), 1.0)
        scale_y = float(oh) / max(float(th), 1.0)
        boxes_np[:, [0, 2]] *= scale_x
        boxes_np[:, [1, 3]] *= scale_y

    return (
        boxes_np,
        scores_fg.detach().cpu().float().numpy(),
        labels_fg.detach().cpu().numpy().astype(np.int64),
    )


def _capture_yolo_pre_nms(
    module: Any,
    prepared: Any,
    orig_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch

    with torch.no_grad():
        raw = module(prepared)
    preds = raw[0] if isinstance(raw, (tuple, list)) else raw
    preds = preds.detach().cpu().float()
    if preds.ndim == 3:
        preds = preds[0]
    if preds.shape[0] < preds.shape[1]:
        preds = preds.transpose(0, 1)

    cx, cy, bw, bh = preds[:, 0], preds[:, 1], preds[:, 2], preds[:, 3]
    cls_scores = preds[:, 4:]
    max_scores, max_labels = cls_scores.max(dim=-1)

    x1 = cx - bw / 2.0
    y1 = cy - bh / 2.0
    x2 = cx + bw / 2.0
    y2 = cy + bh / 2.0
    boxes = torch.stack([x1, y1, x2, y2], dim=-1).numpy()

    if isinstance(prepared, torch.Tensor) and prepared.ndim == 4:
        in_h, in_w = int(prepared.shape[2]), int(prepared.shape[3])
        oh, ow = orig_hw
        boxes[:, [0, 2]] *= float(ow) / max(float(in_w), 1.0)
        boxes[:, [1, 3]] *= float(oh) / max(float(in_h), 1.0)

    return boxes.astype(np.float32), max_scores.numpy().astype(np.float32), max_labels.numpy().astype(np.int64)


def _capture_detr_pre_nms(
    module: Any,
    prepared: Any,
    orig_hw: tuple[int, int],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        outputs = _forward_module_for_arch(module, "detr", prepared)

    logits = outputs.logits[0].detach().cpu().float()
    pred_boxes = outputs.pred_boxes[0].detach().cpu().float()
    probs = F.softmax(logits, dim=-1)[:, :-1]
    scores, labels = probs.max(dim=-1)

    oh, ow = orig_hw
    cx = pred_boxes[:, 0] * float(ow)
    cy = pred_boxes[:, 1] * float(oh)
    bw = pred_boxes[:, 2] * float(ow)
    bh = pred_boxes[:, 3] * float(oh)
    boxes = torch.stack([cx - bw / 2.0, cy - bh / 2.0, cx + bw / 2.0, cy + bh / 2.0], dim=-1).numpy()
    return boxes.astype(np.float32), scores.numpy().astype(np.float32), labels.numpy().astype(np.int64)


def compare_pre_post_nms(
    model_or_adapter: Any,
    image: Any,
    score_threshold: float = 0.25,
    iou_threshold: float = 0.5,
    pre_nms_score_floor: float = 0.05,
    max_pre_nms: int = 500,
    sweep_score_thresholds: Sequence[float] = (0.1, 0.25, 0.5),
    sweep_iou_thresholds: Sequence[float] = (0.3, 0.5, 0.7),
    device: str | None = None,
) -> NMSComparisonResult:
    """Capture actual raw Pre-NMS candidate boxes from Faster R-CNN / YOLO / DETR and compare with Post-NMS."""
    module = _unwrap_module(model_or_adapter)
    arch = _detect_architecture(model_or_adapter)
    orig_hw = _extract_image_hw(image)

    if device is None:
        first_param = next(module.parameters(), None)
        resolved_device = str(first_param.device) if first_param is not None else "cpu"
    else:
        resolved_device = str(device)

    was_training = bool(getattr(module, "training", False))
    module.eval()
    try:
        prepared = _prepare_detector_input(model_or_adapter, image, resolved_device)
        if arch == "faster_rcnn":
            boxes, scores, labels = _capture_faster_rcnn_pre_nms(module, prepared, orig_hw)
            note = "Pre-NMS candidates decoded from ROI head box_predictor before batched_nms."
        elif arch == "yolo":
            boxes, scores, labels = _capture_yolo_pre_nms(module, prepared, orig_hw)
            note = "Pre-NMS candidates extracted from raw YOLO Detect head anchor grid before NMS."
        elif arch == "detr":
            boxes, scores, labels = _capture_detr_pre_nms(module, prepared, orig_hw)
            note = (
                "DETR is natively NMS-free (Hungarian set prediction); "
                "pre-NMS displays raw object queries above score floor vs optional NMS post-filter."
            )
        else:
            raise ValueError(
                f"Automatic Pre-NMS extraction is supported for Faster R-CNN, YOLO, and DETR "
                f"(got {arch!r}). For custom models, call run_nms_comparison_from_candidates()."
            )
    finally:
        module.train(was_training)

    return run_nms_comparison_from_candidates(
        boxes_xyxy=boxes,
        scores=scores,
        labels=labels,
        score_threshold=score_threshold,
        iou_threshold=iou_threshold,
        pre_nms_score_floor=pre_nms_score_floor,
        max_pre_nms=max_pre_nms,
        sweep_score_thresholds=sweep_score_thresholds,
        sweep_iou_thresholds=sweep_iou_thresholds,
        architecture=arch,
        note=note,
    )


def _new_agg_figure(figsize: tuple[float, float], dpi: int = 120) -> Any:
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(fig)
    return fig


def _maybe_save(fig: Any, save_path: Path | str | None) -> None:
    if save_path is not None:
        out = Path(save_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")


def plot_detector_stages(
    stages: DetectorStages,
    max_per_stage: int = 4,
    save_path: Path | str | None = None,
) -> Any:
    """Plot spatial mean activation heatmaps for Backbone, Neck (FPN), and Head stages."""
    rows_spec = [
        ("Backbone", list(stages.backbone.items())[:max_per_stage]),
        ("Neck / FPN", list(stages.neck.items())[:max_per_stage]),
        ("Head", list(stages.head.items())[:max_per_stage]),
    ]
    non_empty = [(label, items) for label, items in rows_spec if items]
    if not non_empty:
        raise ValueError("DetectorStages contains no 2D/3D spatial feature maps to plot.")

    nrows = len(non_empty)
    ncols = max(len(items) for _, items in non_empty)
    fig = _new_agg_figure((ncols * 3.4, nrows * 3.0 + 0.6))

    for r_idx, (stage_label, items) in enumerate(non_empty):
        for c_idx, (name, fmap) in enumerate(items):
            ax = fig.add_subplot(nrows, ncols, r_idx * ncols + c_idx + 1)
            ax.imshow(fmap, cmap="viridis")
            shape = stages.shapes.get(name, fmap.shape)
            ax.set_title(f"{stage_label}: {name}\n{shape}", fontsize=8)
            ax.set_xticks([])
            ax.set_yticks([])

    fig.suptitle(f"Detector Stage Features ({stages.architecture})", fontsize=11)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_pre_post_nms(
    image_rgb: Any,
    nms_result: NMSComparisonResult,
    label_names: Mapping[int, str] | Sequence[str] | None = None,
    max_draw_pre: int = 150,
    save_path: Path | str | None = None,
) -> Any:
    """Plot raw Pre-NMS candidate boxes side by side with Post-NMS detections and sweep counts."""
    from matplotlib.patches import Rectangle

    rgb = np.asarray(image_rgb)
    if rgb.dtype != np.uint8:
        rgb_f = rgb.astype(np.float32)
        if rgb_f.max() <= 1.0:
            rgb_f *= 255.0
        rgb = np.clip(rgb_f, 0.0, 255.0).astype(np.uint8)

    def _resolve_lbl(idx: int) -> str:
        if isinstance(label_names, Mapping):
            return str(label_names.get(idx, idx))
        if isinstance(label_names, Sequence) and 0 <= idx < len(label_names):
            return str(label_names[idx])
        return str(idx)

    fig = _new_agg_figure((13.0, 5.2))

    ax_pre = fig.add_subplot(1, 2, 1)
    ax_pre.imshow(rgb)
    n_draw = min(len(nms_result.pre_nms_boxes_xyxy), int(max_draw_pre))
    for i in range(n_draw):
        x1, y1, x2, y2 = nms_result.pre_nms_boxes_xyxy[i]
        rect = Rectangle(
            (x1, y1),
            max(x2 - x1, 1.0),
            max(y2 - y1, 1.0),
            linewidth=0.8,
            edgecolor="#f97316",
            facecolor="none",
            alpha=0.55,
        )
        ax_pre.add_patch(rect)
    ax_pre.set_title(f"Pre-NMS Candidates (showing {n_draw}/{nms_result.num_pre_nms})", fontsize=10)
    ax_pre.set_xticks([])
    ax_pre.set_yticks([])

    ax_post = fig.add_subplot(1, 2, 2)
    ax_post.imshow(rgb)
    for i in range(len(nms_result.post_nms_boxes_xyxy)):
        x1, y1, x2, y2 = nms_result.post_nms_boxes_xyxy[i]
        score = float(nms_result.post_nms_scores[i])
        label = _resolve_lbl(int(nms_result.post_nms_labels[i]))
        rect = Rectangle(
            (x1, y1),
            max(x2 - x1, 1.0),
            max(y2 - y1, 1.0),
            linewidth=1.8,
            edgecolor="#22c55e",
            facecolor="none",
        )
        ax_post.add_patch(rect)
        ax_post.text(
            x1,
            max(y1 - 3.0, 2.0),
            f"{label}: {score:.2f}",
            fontsize=7,
            color="white",
            bbox={"facecolor": "#15803d", "alpha": 0.75, "pad": 1.2, "edgecolor": "none"},
        )
    ax_post.set_title(
        f"Post-NMS Detections (n={nms_result.num_post_nms}, "
        f"score>={nms_result.score_threshold}, IoU={nms_result.iou_threshold}, "
        f"suppressed={nms_result.suppression_ratio * 100:.1f}%)",
        fontsize=9,
    )
    ax_post.set_xticks([])
    ax_post.set_yticks([])

    fig.suptitle(f"Pre-NMS vs Post-NMS Comparison ({nms_result.architecture})", fontsize=11)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig
