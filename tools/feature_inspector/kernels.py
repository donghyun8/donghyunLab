"""Convolutional filter kernel grid and feature-map channel grid visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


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


def extract_conv_kernels(conv_or_model: Any, layer_name: str | None = None) -> np.ndarray:
    """Return detached `(out_channels, in_channels, kH, kW)` weights from a Conv2d layer."""
    import torch.nn as nn

    target_module: Any = None
    if isinstance(conv_or_model, nn.Conv2d):
        target_module = conv_or_model
    elif layer_name is not None:
        modules = dict(conv_or_model.named_modules())
        if layer_name not in modules:
            raise KeyError(f"Layer {layer_name!r} not found in model.")
        target_module = modules[layer_name]
    else:
        for module in conv_or_model.modules():
            if isinstance(module, nn.Conv2d):
                target_module = module
                break

    if not isinstance(target_module, nn.Conv2d):
        raise ValueError("Target module must be a torch.nn.Conv2d layer.")

    return target_module.weight.detach().cpu().float().numpy()


def plot_conv_kernels(
    conv_or_model: Any,
    layer_name: str | None = None,
    max_filters: int = 64,
    ncols: int = 8,
    in_channel: int | None = None,
    normalize_per_filter: bool = True,
    title: str | None = None,
    save_path: Path | str | None = None,
) -> Any:
    """Visualize Conv2d filter kernels in a clean RGB (in_channels==3) or grayscale grid."""
    weights = extract_conv_kernels(conv_or_model, layer_name=layer_name)
    out_c, in_c, kh, kw = weights.shape
    num_show = min(int(max_filters), out_c)
    cols = max(1, min(int(ncols), num_show))
    rows = int(np.ceil(num_show / cols))

    global_min = float(weights[:num_show].min())
    global_max = float(weights[:num_show].max())

    fig = _new_agg_figure((cols * 1.3, rows * 1.3 + 0.6))
    for idx in range(num_show):
        ax = fig.add_subplot(rows, cols, idx + 1)
        filt = weights[idx]
        if in_c == 3 and in_channel is None:
            patch = np.transpose(filt, (1, 2, 0))
            lo = float(patch.min()) if normalize_per_filter else global_min
            hi = float(patch.max()) if normalize_per_filter else global_max
            norm = (patch - lo) / max(hi - lo, 1e-8)
            ax.imshow(np.clip(norm, 0.0, 1.0), interpolation="nearest")
        else:
            if in_channel is not None:
                if not (0 <= in_channel < in_c):
                    raise IndexError(f"in_channel={in_channel} out of bounds for in_channels={in_c}")
                patch = filt[in_channel]
            else:
                patch = filt.mean(axis=0)
            lo = float(patch.min()) if normalize_per_filter else global_min
            hi = float(patch.max()) if normalize_per_filter else global_max
            norm = (patch - lo) / max(hi - lo, 1e-8)
            ax.imshow(norm, cmap="gray", interpolation="nearest")

        ax.set_title(f"F{idx}", fontsize=7, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])

    default_title = f"Conv2d Filters ({num_show}/{out_c}, {in_c}x{kh}x{kw})"
    fig.suptitle(title or default_title, fontsize=10)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def extract_feature_maps(
    model: Any,
    x: Any,
    layer_name: str,
    batch_index: int = 0,
) -> np.ndarray:
    """Capture a detached `(C, H, W)` feature map from a named layer under `torch.no_grad()`."""
    import torch

    modules = dict(model.named_modules())
    if layer_name not in modules:
        raise KeyError(f"Layer {layer_name!r} not found in model.")

    captured: list[Any] = []

    def _hook(_mod: Any, _inp: Any, out: Any) -> None:
        tensor = out[0] if isinstance(out, (tuple, list)) else out
        captured.append(tensor.detach().cpu().float())

    handle = modules[layer_name].register_forward_hook(_hook)
    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        with torch.no_grad():
            _ = model(x)
    finally:
        handle.remove()
        model.train(was_training)

    if not captured:
        raise RuntimeError(f"Forward hook on {layer_name!r} did not receive a tensor.")

    fmap = captured[0]
    if fmap.ndim != 4:
        raise ValueError(f"Expected 4D (B, C, H, W) feature map from {layer_name!r}, got {tuple(fmap.shape)}")
    return fmap[int(batch_index)].numpy()


def plot_feature_maps(
    feature_map: Any,
    max_channels: int = 32,
    ncols: int = 8,
    cmap: str = "viridis",
    sort_by_energy: bool = False,
    title: str | None = None,
    save_path: Path | str | None = None,
) -> Any:
    """Plot a `(C, H, W)` or `(1, C, H, W)` feature map tensor as a channel grid."""
    if hasattr(feature_map, "detach"):
        arr = feature_map.detach().cpu().float().numpy()
    else:
        arr = np.asarray(feature_map, dtype=np.float32)

    if arr.ndim == 4:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(f"Expected feature_map with shape (C, H, W), got {arr.shape}")

    total_c, h, w = arr.shape
    order = np.arange(total_c)
    if sort_by_energy:
        energies = np.mean(np.abs(arr), axis=(1, 2))
        order = np.argsort(-energies)

    selected = order[: min(int(max_channels), total_c)]
    cols = max(1, min(int(ncols), len(selected)))
    rows = int(np.ceil(len(selected) / cols))

    fig = _new_agg_figure((cols * 1.5, rows * 1.5 + 0.6))
    for plot_idx, ch_idx in enumerate(selected, start=1):
        ax = fig.add_subplot(rows, cols, plot_idx)
        channel = arr[ch_idx]
        ax.imshow(channel, cmap=cmap)
        ax.set_title(f"Ch {int(ch_idx)}", fontsize=7, pad=2)
        ax.set_xticks([])
        ax.set_yticks([])

    default_title = f"Feature Maps ({len(selected)}/{total_c} channels, {h}x{w})"
    fig.suptitle(title or default_title, fontsize=10)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig
