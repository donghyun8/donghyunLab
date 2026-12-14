"""Forward and backward hook manager for layer-wise activation, gradient, and weight analysis."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class TensorStats:
    """Summary statistics and histogram for a single layer tensor."""

    name: str
    shape: tuple[int, ...]
    dtype: str
    mean: float
    std: float
    min_val: float
    max_val: float
    zero_ratio: float
    l2_norm: float
    histogram_counts: tuple[int, ...]
    histogram_edges: tuple[float, ...]


@dataclass
class HookReport:
    """Aggregated forward activations, backward gradients, and parameter weight statistics."""

    activations: dict[str, TensorStats] = field(default_factory=dict)
    gradients: dict[str, TensorStats] = field(default_factory=dict)
    weights: dict[str, TensorStats] = field(default_factory=dict)
    captured_tensors: dict[str, np.ndarray] = field(default_factory=dict)


def _extract_primary_tensor(obj: Any) -> Any | None:
    import torch

    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (tuple, list)):
        for item in obj:
            found = _extract_primary_tensor(item)
            if found is not None:
                return found
    if isinstance(obj, Mapping):
        for item in obj.values():
            found = _extract_primary_tensor(item)
            if found is not None:
                return found
    for attr in ("logits", "last_hidden_state", "pred_logits"):
        if hasattr(obj, attr):
            found = _extract_primary_tensor(getattr(obj, attr))
            if found is not None:
                return found
    return None


def compute_tensor_stats(name: str, tensor: Any, hist_bins: int = 32) -> TensorStats:
    """Compute detached CPU statistics and histogram for a PyTorch tensor."""
    import torch

    with torch.no_grad():
        detached = tensor.detach()
        shape = tuple(int(dim) for dim in detached.shape)
        dtype_str = str(detached.dtype).replace("torch.", "")
        flat = detached.to(device="cpu", dtype=torch.float32).reshape(-1)
        if flat.numel() == 0:
            return TensorStats(
                name=name,
                shape=shape,
                dtype=dtype_str,
                mean=0.0,
                std=0.0,
                min_val=0.0,
                max_val=0.0,
                zero_ratio=0.0,
                l2_norm=0.0,
                histogram_counts=(),
                histogram_edges=(),
            )

        arr = flat.numpy()
        finite = arr[np.isfinite(arr)]
        if finite.size == 0:
            finite = np.zeros((1,), dtype=np.float32)

        zero_ratio = float(np.mean(np.abs(finite) <= 1e-12))
        l2_norm = float(np.linalg.norm(finite, ord=2))
        counts, edges = np.histogram(finite, bins=int(hist_bins))
        return TensorStats(
            name=name,
            shape=shape,
            dtype=dtype_str,
            mean=float(np.mean(finite)),
            std=float(np.std(finite)),
            min_val=float(np.min(finite)),
            max_val=float(np.max(finite)),
            zero_ratio=zero_ratio,
            l2_norm=l2_norm,
            histogram_counts=tuple(int(c) for c in counts),
            histogram_edges=tuple(float(e) for e in edges),
        )


def _default_tracked_types() -> tuple[type, ...]:
    import torch.nn as nn

    return (
        nn.Conv2d,
        nn.Linear,
        nn.BatchNorm2d,
        nn.LayerNorm,
        nn.ReLU,
        nn.ReLU6,
        nn.GELU,
        nn.SiLU,
        nn.LeakyReLU,
        nn.MaxPool2d,
        nn.AvgPool2d,
        nn.MultiheadAttention,
    )


class LayerHookManager:
    """Context-managed forward/backward hook suite for PyTorch models."""

    def __init__(
        self,
        model: Any,
        layer_names: Sequence[str] | None = None,
        layer_types: tuple[type, ...] | None = None,
        capture_gradients: bool = True,
        store_tensors: bool = False,
        hist_bins: int = 32,
    ) -> None:
        self.model = model
        self.layer_names = set(layer_names) if layer_names is not None else None
        self.layer_types = layer_types if layer_types is not None else _default_tracked_types()
        self.capture_gradients = bool(capture_gradients)
        self.store_tensors = bool(store_tensors)
        self.hist_bins = int(hist_bins)
        self._handles: list[Any] = []
        self.report = HookReport()

    def _should_hook(self, name: str, module: Any) -> bool:
        if not name:
            return False
        if self.layer_names is not None:
            return name in self.layer_names
        return isinstance(module, self.layer_types)

    def _make_forward_hook(self, name: str) -> Any:
        def _hook(_module: Any, _inputs: Any, output: Any) -> None:
            tensor = _extract_primary_tensor(output)
            if tensor is None:
                return
            self.report.activations[name] = compute_tensor_stats(name, tensor, hist_bins=self.hist_bins)
            if self.store_tensors:
                self.report.captured_tensors[name] = tensor.detach().cpu().float().numpy()

        return _hook

    def _make_backward_hook(self, name: str) -> Any:
        def _hook(_module: Any, _grad_input: Any, grad_output: Any) -> None:
            tensor = _extract_primary_tensor(grad_output)
            if tensor is None:
                return
            self.report.gradients[name] = compute_tensor_stats(name, tensor, hist_bins=self.hist_bins)

        return _hook

    def _make_weight_grad_hook(self, name: str) -> Any:
        def _hook(grad: Any) -> None:
            if grad is None:
                return
            self.report.gradients[name] = compute_tensor_stats(name, grad, hist_bins=self.hist_bins)

        return _hook

    def attach(self) -> LayerHookManager:
        """Register forward and optional backward gradient hooks on matching submodules."""
        self.remove()
        import torch

        for name, module in self.model.named_modules():
            if not self._should_hook(name, module):
                continue
            self._handles.append(module.register_forward_hook(self._make_forward_hook(name)))
            if not self.capture_gradients:
                continue

            weight = getattr(module, "weight", None)
            if isinstance(weight, torch.Tensor) and weight.requires_grad:
                self._handles.append(weight.register_hook(self._make_weight_grad_hook(name)))
            elif not bool(getattr(module, "inplace", False)):
                if not any(
                    bool(getattr(m, "inplace", False)) for m in self.model.modules()
                ):
                    self._handles.append(
                        module.register_full_backward_hook(self._make_backward_hook(name))
                    )
        return self

    def capture_weights(self) -> dict[str, TensorStats]:
        """Collect weight tensor distributions for all matching parameterized layers."""
        for name, module in self.model.named_modules():
            if not self._should_hook(name, module):
                continue
            weight = getattr(module, "weight", None)
            if weight is not None:
                self.report.weights[name] = compute_tensor_stats(name, weight, hist_bins=self.hist_bins)
        return self.report.weights

    def clear(self) -> None:
        """Reset recorded activations, gradients, weights, and cached tensors."""
        self.report = HookReport()

    def remove(self) -> None:
        """Detach all registered PyTorch hook handles."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> LayerHookManager:
        return self.attach()

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        self.remove()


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


def plot_activation_stats(
    report: HookReport,
    title: str = "Layer-wise Activation Statistics",
    save_path: Path | str | None = None,
) -> Any:
    """Plot activation mean/std and zero (dead-ReLU) ratio across hooked layers."""
    if not report.activations:
        raise ValueError("HookReport contains no captured activations.")

    names = list(report.activations.keys())
    means = [report.activations[n].mean for n in names]
    stds = [report.activations[n].std for n in names]
    zeros = [report.activations[n].zero_ratio * 100.0 for n in names]
    x = np.arange(len(names))

    fig = _new_agg_figure((max(8.0, len(names) * 0.6), 6.5))
    ax1 = fig.add_subplot(2, 1, 1)
    ax1.errorbar(x, means, yerr=stds, fmt="-o", capsize=3, color="#2563eb", ecolor="#93c5fd")
    ax1.axhline(0.0, color="#64748b", linestyle="--", linewidth=0.8)
    ax1.set_ylabel("Mean +/- Std")
    ax1.set_title(title)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax1.grid(True, linestyle="--", alpha=0.3)

    ax2 = fig.add_subplot(2, 1, 2)
    ax2.bar(x, zeros, color="#f97316", alpha=0.85)
    ax2.set_ylabel("Zero Ratio (%)")
    ax2.set_ylim(0, 105)
    ax2.set_xticks(x)
    ax2.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.3)

    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_gradient_norms(
    report: HookReport,
    title: str = "Layer-wise Gradient L2 Norms",
    save_path: Path | str | None = None,
) -> Any:
    """Plot layer-wise gradient L2 norms on a log scale to diagnose vanishing/exploding gradients."""
    if not report.gradients:
        raise ValueError("HookReport contains no captured gradients.")

    names = list(report.gradients.keys())
    norms = [max(report.gradients[n].l2_norm, 1e-12) for n in names]
    x = np.arange(len(names))

    fig = _new_agg_figure((max(8.0, len(names) * 0.55), 4.5))
    ax = fig.add_subplot(1, 1, 1)
    ax.plot(x, norms, marker="o", linewidth=2.0, color="#dc2626")
    ax.set_yscale("log")
    ax.set_ylabel("Gradient L2 Norm (log)")
    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right", fontsize=8)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)

    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig


def plot_distribution_grid(
    stats_map: Mapping[str, TensorStats],
    title: str = "Layer Tensor Distributions",
    max_layers: int = 12,
    ncols: int = 4,
    save_path: Path | str | None = None,
) -> Any:
    """Render a grid of histograms from activation, gradient, or weight TensorStats."""
    items = list(stats_map.items())[: int(max_layers)]
    if not items:
        raise ValueError("stats_map must contain at least one TensorStats entry.")

    cols = max(1, min(int(ncols), len(items)))
    rows = int(np.ceil(len(items) / cols))
    fig = _new_agg_figure((cols * 3.4, rows * 2.6))

    for idx, (name, stat) in enumerate(items, start=1):
        ax = fig.add_subplot(rows, cols, idx)
        if stat.histogram_counts and len(stat.histogram_edges) == len(stat.histogram_counts) + 1:
            edges = np.asarray(stat.histogram_edges, dtype=np.float32)
            counts = np.asarray(stat.histogram_counts, dtype=np.float32)
            widths = np.diff(edges)
            ax.bar(edges[:-1], counts, width=widths, align="edge", color="#0f766e", alpha=0.8)
        ax.set_title(f"{name}\nmu={stat.mean:.3f}, sd={stat.std:.3f}", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, linestyle="--", alpha=0.25)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    _maybe_save(fig, save_path)
    return fig
