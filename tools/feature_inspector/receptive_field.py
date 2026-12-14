"""Analytic Theoretical Receptive Field (TRF) and Empirical Effective Receptive Field (ERF)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


@dataclass(frozen=True)
class LayerRFSpec:
    """Analytic receptive field geometry after a spatial layer."""

    name: str
    layer_type: str
    kernel_size: tuple[int, int]
    stride: tuple[int, int]
    padding: tuple[int, int]
    dilation: tuple[int, int]
    rf: tuple[int, int]
    jump: tuple[int, int]
    start: tuple[float, float]
    output_size: tuple[int, int] | None


@dataclass(frozen=True)
class ERFResult:
    """Empirical Effective Receptive Field (Luo et al., NeurIPS 2016) measurement."""

    heatmap: np.ndarray
    peak_coord: tuple[int, int]
    energy_radii_px: dict[str, float]
    effective_area_ratio: float
    input_shape: tuple[int, int, int]
    target_layer_name: str
    num_samples: int


def _to_pair(value: Any, default: int = 1) -> tuple[int, int]:
    if value is None:
        return (default, default)
    if isinstance(value, (tuple, list)):
        if len(value) == 1:
            return (int(value[0]), int(value[0]))
        return (int(value[0]), int(value[1]))
    return (int(value), int(value))


def _is_branch_or_se_module(name: str, module: Any, se_prefixes: set[str]) -> bool:
    parts = [p.lower() for p in name.split(".")]
    if any(
        token in part
        for part in parts
        for token in ("downsample", "shortcut", "skip", "squeeze", "excitation")
    ):
        return True
    if any(part == "se" for part in parts):
        return True
    if any(name == pfx or name.startswith(f"{pfx}.") for pfx in se_prefixes):
        return True
    return False


def _extract_spatial_layers(
    model_or_layers: Any,
    ignore_downsample: bool = True,
) -> list[dict[str, Any]]:
    import torch.nn as nn

    if isinstance(model_or_layers, nn.Module):
        se_prefixes: set[str] = set()
        for name, mod in model_or_layers.named_modules():
            if not name:
                continue
            cls_low = type(mod).__name__.lower()
            if "squeezeexcitation" in cls_low or cls_low in ("semodule", "seblock"):
                se_prefixes.add(name)

        extracted: list[dict[str, Any]] = []
        for name, mod in model_or_layers.named_modules():
            if not name:
                continue
            if ignore_downsample and _is_branch_or_se_module(name, mod, se_prefixes):
                continue
            if isinstance(mod, nn.Conv2d):
                extracted.append(
                    {
                        "name": name,
                        "layer_type": "Conv2d",
                        "kernel_size": _to_pair(mod.kernel_size),
                        "stride": _to_pair(mod.stride),
                        "padding": _to_pair(mod.padding) if not isinstance(mod.padding, str) else (0, 0),
                        "dilation": _to_pair(mod.dilation),
                    }
                )
            elif isinstance(mod, (nn.MaxPool2d, nn.AvgPool2d)):
                extracted.append(
                    {
                        "name": name,
                        "layer_type": type(mod).__name__,
                        "kernel_size": _to_pair(mod.kernel_size),
                        "stride": _to_pair(mod.stride if mod.stride is not None else mod.kernel_size),
                        "padding": _to_pair(mod.padding, default=0),
                        "dilation": _to_pair(getattr(mod, "dilation", 1), default=1),
                    }
                )
            elif isinstance(mod, nn.AdaptiveAvgPool2d):
                out_sz = _to_pair(mod.output_size, default=1)
                if out_sz == (1, 1):
                    extracted.append(
                        {
                            "name": name,
                            "layer_type": "GlobalAvgPool2d",
                            "global_pool": True,
                        }
                    )
        return extracted

    layers: list[dict[str, Any]] = []
    for idx, item in enumerate(model_or_layers):
        if isinstance(item, Mapping):
            layers.append(
                {
                    "name": str(item.get("name", f"layer_{idx}")),
                    "layer_type": str(item.get("layer_type", "Conv2d")),
                    "kernel_size": _to_pair(item.get("kernel_size", 3)),
                    "stride": _to_pair(item.get("stride", 1)),
                    "padding": _to_pair(item.get("padding", 0), default=0),
                    "dilation": _to_pair(item.get("dilation", 1)),
                    "global_pool": bool(item.get("global_pool", False)),
                }
            )
        else:
            layers.extend(_extract_spatial_layers(item, ignore_downsample=ignore_downsample))
    return layers


def compute_theoretical_rf(
    model_or_layers: Any,
    input_size: tuple[int, int] | None = None,
    ignore_downsample: bool = True,
) -> list[LayerRFSpec]:
    """Compute analytic receptive field, effective stride (jump), and center start per layer."""
    layers = _extract_spatial_layers(model_or_layers, ignore_downsample=ignore_downsample)

    rf_h, rf_w = 1, 1
    jump_h, jump_w = 1, 1
    start_h, start_w = 0.5, 0.5
    cur_h, cur_w = (int(input_size[0]), int(input_size[1])) if input_size is not None else (None, None)

    results: list[LayerRFSpec] = []
    for layer in layers:
        if layer.get("global_pool", False):
            kh = cur_h if cur_h is not None else 1
            kw = cur_w if cur_w is not None else 1
            rf_h = rf_h + (kh - 1) * jump_h
            rf_w = rf_w + (kw - 1) * jump_w
            if cur_h is not None and cur_w is not None:
                start_h = cur_h * jump_h / 2.0
                start_w = cur_w * jump_w / 2.0
                cur_h, cur_w = 1, 1
            results.append(
                LayerRFSpec(
                    name=layer["name"],
                    layer_type=layer["layer_type"],
                    kernel_size=(kh, kw),
                    stride=(1, 1),
                    padding=(0, 0),
                    dilation=(1, 1),
                    rf=(rf_h, rf_w),
                    jump=(jump_h, jump_w),
                    start=(start_h, start_w),
                    output_size=(cur_h, cur_w) if cur_h is not None and cur_w is not None else None,
                )
            )
            continue

        kh, kw = layer["kernel_size"]
        sh, sw = layer["stride"]
        ph, pw = layer["padding"]
        dh, dw = layer["dilation"]

        eff_kh = (kh - 1) * dh + 1
        eff_kw = (kw - 1) * dw + 1

        rf_h = rf_h + (eff_kh - 1) * jump_h
        rf_w = rf_w + (eff_kw - 1) * jump_w
        start_h = start_h + ((eff_kh - 1) / 2.0 - ph) * jump_h
        start_w = start_w + ((eff_kw - 1) / 2.0 - pw) * jump_w
        jump_h = jump_h * sh
        jump_w = jump_w * sw

        out_size: tuple[int, int] | None = None
        if cur_h is not None and cur_w is not None:
            cur_h = max(1, math.floor((cur_h + 2 * ph - eff_kh) / sh) + 1)
            cur_w = max(1, math.floor((cur_w + 2 * pw - eff_kw) / sw) + 1)
            out_size = (cur_h, cur_w)

        results.append(
            LayerRFSpec(
                name=layer["name"],
                layer_type=layer["layer_type"],
                kernel_size=(kh, kw),
                stride=(sh, sw),
                padding=(ph, pw),
                dilation=(dh, dw),
                rf=(rf_h, rf_w),
                jump=(jump_h, jump_w),
                start=(start_h, start_w),
                output_size=out_size,
            )
        )

    return results


def _resolve_target_module(model: Any, target_layer: str | Any | None) -> tuple[str, Any | None]:
    if target_layer is None:
        return ("output", None)
    if isinstance(target_layer, str):
        modules = dict(model.named_modules())
        if target_layer not in modules:
            raise KeyError(f"Target layer {target_layer!r} not found in model.")
        return (target_layer, modules[target_layer])
    for name, mod in model.named_modules():
        if mod is target_layer:
            return (name or type(target_layer).__name__, target_layer)
    return (type(target_layer).__name__, target_layer)


def _compute_energy_radii(heatmap: np.ndarray, peak_coord: tuple[int, int]) -> dict[str, float]:
    h, w = heatmap.shape
    yy, xx = np.indices((h, w))
    cy, cx = peak_coord
    dists = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2).reshape(-1)
    weights = np.maximum(heatmap.reshape(-1), 0.0)
    total = float(weights.sum())
    if total <= 1e-12:
        return {"r20": 0.0, "r50": 0.0, "r95": 0.0}

    order = np.argsort(dists)
    sorted_dists = dists[order]
    cum_energy = np.cumsum(weights[order]) / total

    radii: dict[str, float] = {}
    for pct, key in ((0.20, "r20"), (0.50, "r50"), (0.95, "r95")):
        idx = int(np.searchsorted(cum_energy, pct))
        idx = min(idx, len(sorted_dists) - 1)
        radii[key] = float(sorted_dists[idx])
    return radii


def compute_effective_rf(
    model: Any,
    target_layer: str | Any | None = None,
    input_shape: tuple[int, int, int] = (3, 224, 224),
    inputs: Any | None = None,
    num_samples: int = 1,
    device: str | None = None,
    abs_grad: bool = True,
    seed: int = 42,
) -> ERFResult:
    """Measure Empirical Effective Receptive Field via central-pixel gradient backpropagation."""
    import torch

    if device is None:
        first_param = next(model.parameters(), None)
        resolved_device = str(first_param.device) if first_param is not None else "cpu"
    else:
        resolved_device = str(device)

    layer_name, target_mod = _resolve_target_module(model, target_layer)
    captured: list[Any] = []
    handle = None
    if target_mod is not None:
        def _hook(_m: Any, _inp: Any, out: Any) -> None:
            tensor = out[0] if isinstance(out, (tuple, list)) else out
            captured.append(tensor)

        handle = target_mod.register_forward_hook(_hook)

    orig_param_grad = [p.requires_grad for p in model.parameters()]
    was_training = bool(getattr(model, "training", False))
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    accum_map: np.ndarray | None = None
    sample_count = 0
    actual_shape = input_shape

    try:
        if inputs is not None:
            if inputs.ndim == 3:
                batch_inputs = [inputs.unsqueeze(0)]
            else:
                batch_inputs = [inputs[i : i + 1] for i in range(min(inputs.shape[0], int(num_samples)))]
            actual_shape = tuple(int(v) for v in batch_inputs[0].shape[1:])
        else:
            c, h, w = (int(input_shape[0]), int(input_shape[1]), int(input_shape[2]))
            batch_inputs = [
                torch.randn((1, c, h, w), generator=generator) for _ in range(int(num_samples))
            ]

        for sample in batch_inputs:
            captured.clear()
            x = sample.to(device=resolved_device, dtype=torch.float32).detach().clone().requires_grad_(True)
            out = model(x)
            target_tensor = captured[0] if captured else (out[0] if isinstance(out, (tuple, list)) else out)

            if target_tensor.ndim != 4:
                raise ValueError(
                    f"ERF requires a 4D spatial feature map (B, C, H, W) at {layer_name!r}, "
                    f"got shape {tuple(target_tensor.shape)}"
                )

            center_h = target_tensor.shape[2] // 2
            center_w = target_tensor.shape[3] // 2
            central_activation = target_tensor[0, :, center_h, center_w].sum()

            grad_x = torch.autograd.grad(central_activation, x, retain_graph=False, create_graph=False)[0]
            grad_mag = grad_x.abs() if abs_grad else torch.relu(grad_x)
            spatial = grad_mag[0].sum(dim=0).detach().cpu().numpy()

            accum_map = spatial if accum_map is None else (accum_map + spatial)
            sample_count += 1
    finally:
        if handle is not None:
            handle.remove()
        for param, flag in zip(model.parameters(), orig_param_grad):
            param.requires_grad_(flag)
        model.train(was_training)

    if accum_map is None or sample_count == 0:
        raise RuntimeError("Failed to accumulate ERF gradients from any input sample.")
    avg_map = accum_map / float(sample_count)
    peak_val = float(avg_map.max())
    norm_map = avg_map / peak_val if peak_val > 1e-12 else np.zeros_like(avg_map)

    flat_peak = int(np.argmax(norm_map))
    peak_y, peak_x = divmod(flat_peak, norm_map.shape[1])
    energy_radii = _compute_energy_radii(norm_map, (peak_y, peak_x))
    effective_area_ratio = float(np.mean(norm_map >= 0.05))

    return ERFResult(
        heatmap=norm_map.astype(np.float32),
        peak_coord=(int(peak_y), int(peak_x)),
        energy_radii_px=energy_radii,
        effective_area_ratio=effective_area_ratio,
        input_shape=actual_shape,
        target_layer_name=layer_name,
        num_samples=sample_count,
    )


def plot_receptive_field(
    erf_result: ERFResult,
    trf_specs: Sequence[LayerRFSpec] | None = None,
    title: str | None = None,
    save_path: Path | str | None = None,
) -> Any:
    """Plot ERF 2D heatmap, central cross-section profile, and optional TRF growth curve."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    ncols = 3 if trf_specs else 2
    fig = Figure(figsize=(4.8 * ncols, 4.2), dpi=120)
    FigureCanvasAgg(fig)

    ax1 = fig.add_subplot(1, ncols, 1)
    im = ax1.imshow(erf_result.heatmap, cmap="inferno", vmin=0.0, vmax=1.0)
    py, px = erf_result.peak_coord
    ax1.scatter([px], [py], color="#38bdf8", s=24, marker="+")
    ax1.set_title(
        f"ERF ({erf_result.target_layer_name})\n"
        f"r50={erf_result.energy_radii_px['r50']:.1f}px, area(>5%)={erf_result.effective_area_ratio*100:.1f}%",
        fontsize=9,
    )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    ax2 = fig.add_subplot(1, ncols, 2)
    h_slice = erf_result.heatmap[py, :]
    v_slice = erf_result.heatmap[:, px]
    ax2.plot(h_slice, label="Horizontal slice", color="#2563eb")
    ax2.plot(v_slice, label="Vertical slice", color="#ea580c", linestyle="--")
    ax2.set_title("Central Sensitivity Profile", fontsize=9)
    ax2.set_xlabel("Pixel coordinate")
    ax2.set_ylabel("Normalized |grad|")
    ax2.legend(fontsize=8)
    ax2.grid(True, linestyle="--", alpha=0.3)

    if trf_specs:
        ax3 = fig.add_subplot(1, ncols, 3)
        rf_vals = [spec.rf[0] for spec in trf_specs]
        idx = np.arange(len(rf_vals))
        ax3.plot(idx, rf_vals, marker="o", color="#059669")
        ax3.set_title(f"Theoretical RF Growth (final={rf_vals[-1]}px)", fontsize=9)
        ax3.set_xlabel("Spatial Layer Index")
        ax3.set_ylabel("TRF Size (px)")
        ax3.grid(True, linestyle="--", alpha=0.3)

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig
