"""Grad-CAM for CNNs and Attention Rollout / Last-Block Attention Maps for Vision Transformers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CAMResult:
    """Output of a single-image Grad-CAM computation."""

    heatmap: np.ndarray
    raw_cam: np.ndarray
    class_idx: int
    score: float
    target_layer_name: str


@dataclass(frozen=True)
class AttentionMapResult:
    """Output of ViT Attention Rollout and Last-Block Attention Map extraction."""

    rollout_map: np.ndarray
    last_block_map: np.ndarray
    per_layer_maps: tuple[np.ndarray, ...]
    grid_size: tuple[int, int]
    num_heads: int


def _resolve_layer(model: Any, target_layer: str | Any) -> tuple[str, Any]:
    if isinstance(target_layer, str):
        modules = dict(model.named_modules())
        if target_layer not in modules:
            raise KeyError(f"Target layer {target_layer!r} not found in model.")
        return (target_layer, modules[target_layer])
    for name, mod in model.named_modules():
        if mod is target_layer:
            return (name or type(target_layer).__name__, target_layer)
    return (type(target_layer).__name__, target_layer)


def _normalize_01(arr: np.ndarray) -> np.ndarray:
    lo = float(arr.min())
    hi = float(arr.max())
    if hi - lo <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - lo) / (hi - lo)).astype(np.float32)


def _extract_logits(output: Any) -> Any:
    import torch

    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "logits"):
        return output.logits
    if isinstance(output, (tuple, list)) and len(output) > 0:
        return output[0]
    raise TypeError(f"Unsupported model output type for Grad-CAM: {type(output).__name__}")


class GradCAM:
    """VRAM-safe batch=1 Grad-CAM (Selvaraju et al., ICCV 2017) for CNNs."""

    def __init__(self, model: Any, target_layer: str | Any) -> None:
        self.model = model
        self.layer_name, self.target_module = _resolve_layer(model, target_layer)

    def compute(
        self,
        input_tensor: Any,
        class_idx: int | None = None,
        upsample_size: tuple[int, int] | None = None,
    ) -> CAMResult:
        """Compute normalized Grad-CAM heatmap for a single `(1, C, H, W)` or `(C, H, W)` tensor."""
        import torch
        import torch.nn.functional as F

        if input_tensor.ndim == 3:
            x_in = input_tensor.unsqueeze(0)
        elif input_tensor.ndim == 4:
            if input_tensor.shape[0] != 1:
                raise ValueError(
                    f"GradCAM enforces batch=1 for 8 GB VRAM safety, got batch={input_tensor.shape[0]}."
                )
            x_in = input_tensor
        else:
            raise ValueError(f"Expected 3D or 4D input tensor, got shape {tuple(input_tensor.shape)}")

        target_h, target_w = upsample_size if upsample_size is not None else (int(x_in.shape[2]), int(x_in.shape[3]))
        activations: list[Any] = []

        def _fwd_hook(_mod: Any, _inp: Any, out: Any) -> None:
            tensor = out[0] if isinstance(out, (tuple, list)) else out
            activations.append(tensor)

        handle = self.target_module.register_forward_hook(_fwd_hook)
        orig_param_grad = [p.requires_grad for p in self.model.parameters()]
        was_training = bool(getattr(self.model, "training", False))
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)

        try:
            x = x_in.detach().clone().requires_grad_(True)
            output = self.model(x)
            logits = _extract_logits(output)
            if logits.ndim == 1:
                logits = logits.unsqueeze(0)

            resolved_idx = int(torch.argmax(logits[0]).item()) if class_idx is None else int(class_idx)
            target_score = logits[0, resolved_idx]

            if not activations:
                raise RuntimeError(f"GradCAM hook on {self.layer_name!r} captured no activation.")
            act = activations[0]
            if act.ndim != 4:
                raise ValueError(
                    f"GradCAM expects a 4D feature map (1, C, H, W) at {self.layer_name!r}, "
                    f"got {tuple(act.shape)}"
                )

            grads = torch.autograd.grad(target_score, act, retain_graph=False, create_graph=False)[0]
            weights = grads.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))
            raw_cam = cam[0, 0].detach().cpu().float().numpy()

            upsampled = F.interpolate(
                cam,
                size=(target_h, target_w),
                mode="bilinear",
                align_corners=False,
            )
            heatmap = _normalize_01(upsampled[0, 0].detach().cpu().float().numpy())
            score_val = float(target_score.detach().cpu().item())
        finally:
            handle.remove()
            for param, flag in zip(self.model.parameters(), orig_param_grad):
                param.requires_grad_(flag)
            self.model.train(was_training)

        return CAMResult(
            heatmap=heatmap,
            raw_cam=raw_cam,
            class_idx=resolved_idx,
            score=score_val,
            target_layer_name=self.layer_name,
        )


def _fuse_heads(attn: np.ndarray, head_fusion: str) -> np.ndarray:
    mode = head_fusion.lower().strip()
    if mode == "mean":
        return attn.mean(axis=0)
    if mode == "max":
        return attn.max(axis=0)
    if mode == "min":
        return attn.min(axis=0)
    raise ValueError(f"Unsupported head_fusion {head_fusion!r}; expected 'mean', 'max', or 'min'.")


def _attention_to_grid(
    attn_matrix: np.ndarray,
    num_prefix_tokens: int,
    grid_size: tuple[int, int] | None,
) -> tuple[np.ndarray, tuple[int, int]]:
    num_tokens = attn_matrix.shape[-1]
    num_patches = num_tokens - num_prefix_tokens
    if num_patches <= 0:
        raise ValueError(
            f"Attention matrix of size {num_tokens} has no patch tokens after {num_prefix_tokens} prefix tokens."
        )

    if num_prefix_tokens > 0:
        patch_scores = attn_matrix[0, num_prefix_tokens:]
    else:
        patch_scores = attn_matrix.mean(axis=0)

    if grid_size is None:
        side = int(round(math.sqrt(num_patches)))
        if side * side != num_patches:
            raise ValueError(
                f"Cannot infer square patch grid from {num_patches} patches; pass grid_size=(gh, gw)."
            )
        gh, gw = side, side
    else:
        gh, gw = int(grid_size[0]), int(grid_size[1])

    grid = patch_scores[: gh * gw].reshape(gh, gw)
    return _normalize_01(grid), (gh, gw)


def _upsample_map(grid_2d: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    import torch
    import torch.nn.functional as F

    tensor = torch.from_numpy(grid_2d.astype(np.float32))[None, None, :, :]
    resized = F.interpolate(tensor, size=target_size, mode="bilinear", align_corners=False)
    return _normalize_01(resized[0, 0].numpy())


class ViTAttentionVisualizer:
    """Attention Rollout (Abnar & Zuidema, 2020) and Last-Block Attention Maps for timm/custom ViTs."""

    def __init__(self, model: Any, num_prefix_tokens: int | None = None) -> None:
        self.model = model
        if num_prefix_tokens is not None:
            self.num_prefix_tokens = int(num_prefix_tokens)
        else:
            self.num_prefix_tokens = int(getattr(model, "num_prefix_tokens", 1))

    def compute(
        self,
        input_tensor: Any,
        head_fusion: str = "mean",
        discard_ratio: float = 0.0,
        grid_size: tuple[int, int] | None = None,
        upsample_size: tuple[int, int] | None = None,
    ) -> AttentionMapResult:
        """Capture per-block attention maps under `torch.no_grad()` with batch=1."""
        import torch

        if input_tensor.ndim == 3:
            x_in = input_tensor.unsqueeze(0)
        elif input_tensor.ndim == 4:
            if input_tensor.shape[0] != 1:
                raise ValueError(
                    f"ViTAttentionVisualizer enforces batch=1 for 8 GB VRAM safety, got batch={input_tensor.shape[0]}."
                )
            x_in = input_tensor
        else:
            raise ValueError(f"Expected 3D or 4D input tensor, got shape {tuple(input_tensor.shape)}")

        target_size = upsample_size if upsample_size is not None else (int(x_in.shape[2]), int(x_in.shape[3]))
        captured_attns: list[np.ndarray] = []
        handles: list[Any] = []
        saved_fused_flags: list[tuple[Any, bool]] = []

        for name, mod in self.model.named_modules():
            if hasattr(mod, "fused_attn"):
                saved_fused_flags.append((mod, bool(mod.fused_attn)))
                mod.fused_attn = False
            if name.endswith("attn_drop"):
                def _attn_drop_hook(_m: Any, inputs: tuple[Any, ...], _out: Any) -> None:
                    if inputs and isinstance(inputs[0], torch.Tensor) and inputs[0].ndim == 4:
                        captured_attns.append(inputs[0][0].detach().cpu().float().numpy())

                handles.append(mod.register_forward_hook(_attn_drop_hook))

        if not handles:
            for mod in self.model.modules():
                if isinstance(mod, torch.nn.MultiheadAttention):
                    def _mha_hook(_m: Any, _inputs: Any, output: Any) -> None:
                        if isinstance(output, tuple) and len(output) > 1 and isinstance(output[1], torch.Tensor):
                            weights = output[1].detach().cpu().float()
                            if weights.ndim == 3:
                                weights = weights.unsqueeze(1)
                            captured_attns.append(weights[0].numpy())

                    handles.append(mod.register_forward_hook(_mha_hook))

        was_training = bool(getattr(self.model, "training", False))
        self.model.eval()
        try:
            with torch.no_grad():
                _ = self.model(x_in)
        finally:
            for handle in handles:
                handle.remove()
            for mod, orig_flag in saved_fused_flags:
                mod.fused_attn = orig_flag
            self.model.train(was_training)

        if not captured_attns:
            raise RuntimeError(
                "No 4D attention weight matrices were captured. "
                "Ensure the ViT exposes `attn_drop` (timm Attention) or MultiheadAttention weights."
            )

        num_heads = int(captured_attns[0].shape[0])
        num_tokens = int(captured_attns[0].shape[-1])
        rollout = np.eye(num_tokens, dtype=np.float32)
        per_layer_maps: list[np.ndarray] = []
        resolved_grid: tuple[int, int] = (1, 1)

        for attn in captured_attns:
            fused = _fuse_heads(attn, head_fusion=head_fusion).copy()
            if discard_ratio > 0.0:
                flat = fused.reshape(-1)
                k_drop = int(flat.size * min(max(discard_ratio, 0.0), 0.95))
                if k_drop > 0:
                    drop_indices = np.argsort(flat)[:k_drop]
                    flat[drop_indices] = 0.0
                    fused = flat.reshape(fused.shape)

            layer_grid, resolved_grid = _attention_to_grid(fused, self.num_prefix_tokens, grid_size)
            per_layer_maps.append(_upsample_map(layer_grid, target_size))

            augmented = 0.5 * fused + 0.5 * np.eye(num_tokens, dtype=np.float32)
            row_sums = augmented.sum(axis=-1, keepdims=True)
            augmented = augmented / np.maximum(row_sums, 1e-8)
            rollout = augmented @ rollout

        rollout_grid, resolved_grid = _attention_to_grid(rollout, self.num_prefix_tokens, grid_size)
        rollout_map = _upsample_map(rollout_grid, target_size)
        last_block_map = per_layer_maps[-1]

        return AttentionMapResult(
            rollout_map=rollout_map,
            last_block_map=last_block_map,
            per_layer_maps=tuple(per_layer_maps),
            grid_size=resolved_grid,
            num_heads=num_heads,
        )


def _prepare_rgb_image(image_rgb: Any) -> np.ndarray:
    arr = np.asarray(image_rgb)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.dtype != np.uint8:
        arr_f = arr.astype(np.float32)
        if arr_f.max() <= 1.0:
            arr_f = arr_f * 255.0
        arr = np.clip(arr_f, 0.0, 255.0).astype(np.uint8)
    return arr


def overlay_heatmap_on_image(
    image_rgb: Any,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    cmap: str = "jet",
) -> np.ndarray:
    """Blend a `[0, 1]` 2D heatmap onto an RGB uint8 image."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib import colormaps

    rgb = _prepare_rgb_image(image_rgb)
    h, w = rgb.shape[:2]
    hm = _normalize_01(np.asarray(heatmap, dtype=np.float32))
    if hm.shape != (h, w):
        hm = _upsample_map(hm, (h, w))

    colored = (colormaps[cmap](hm)[..., :3] * 255.0).astype(np.float32)
    blended = (1.0 - float(alpha)) * rgb.astype(np.float32) + float(alpha) * colored
    return np.clip(blended, 0.0, 255.0).astype(np.uint8)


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


def plot_cam_comparison(
    image_rgb: Any,
    cam_result: CAMResult | np.ndarray,
    title: str = "Grad-CAM Visualization",
    alpha: float = 0.45,
    cmap: str = "jet",
    save_path: Path | str | None = None,
) -> Any:
    """Plot original image, Grad-CAM heatmap, and blended overlay side by side."""
    rgb = _prepare_rgb_image(image_rgb)
    heatmap = cam_result.heatmap if isinstance(cam_result, CAMResult) else np.asarray(cam_result, dtype=np.float32)
    overlay = overlay_heatmap_on_image(rgb, heatmap, alpha=alpha, cmap=cmap)

    fig = _new_agg_figure((12.0, 4.0))
    panels = [
        (rgb, "Original Image", None),
        (heatmap, "Grad-CAM Heatmap", cmap),
        (overlay, "Overlay", None),
    ]
    for idx, (img, subtitle, panel_cmap) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 3, idx)
        ax.imshow(img, cmap=panel_cmap)
        ax.set_title(subtitle, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    if isinstance(cam_result, CAMResult):
        fig.suptitle(
            f"{title} (class={cam_result.class_idx}, score={cam_result.score:.3f}, layer={cam_result.target_layer_name})",
            fontsize=10,
        )
    else:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_vit_attention(
    image_rgb: Any,
    attention_result: AttentionMapResult,
    title: str = "ViT Attention Visualization",
    alpha: float = 0.5,
    cmap: str = "inferno",
    save_path: Path | str | None = None,
) -> Any:
    """Plot original image alongside Last-Block Attention and Attention Rollout overlays."""
    rgb = _prepare_rgb_image(image_rgb)
    last_overlay = overlay_heatmap_on_image(rgb, attention_result.last_block_map, alpha=alpha, cmap=cmap)
    rollout_overlay = overlay_heatmap_on_image(rgb, attention_result.rollout_map, alpha=alpha, cmap=cmap)

    fig = _new_agg_figure((12.0, 4.0))
    panels = [
        (rgb, "Original Image"),
        (last_overlay, "Last-Block Attention"),
        (rollout_overlay, "Attention Rollout"),
    ]
    for idx, (img, subtitle) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 3, idx)
        ax.imshow(img)
        ax.set_title(subtitle, fontsize=10)
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        f"{title} (grid={attention_result.grid_size[0]}x{attention_result.grid_size[1]}, "
        f"heads={attention_result.num_heads}, layers={len(attention_result.per_layer_maps)})",
        fontsize=10,
    )
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig
