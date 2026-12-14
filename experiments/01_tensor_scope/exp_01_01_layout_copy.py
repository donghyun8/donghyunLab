"""Experiment 01-01: Tensor Layout & Copy Analysis (Stride, Storage, Channels Last, ResNet-18)."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
SRC_DIR = REPO_ROOT / "src"
for _candidate in (str(REPO_ROOT), str(SRC_DIR)):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

from cvwb.config import WorkbenchConfig, load_config
from cvwb.env import already_imported_ml_libs, bootstrap, resolve_device

DEFAULT_SUBDIR = Path("experiments") / "01_tensor_scope" / "exp_01_01"
_BOOTSTRAPPED = False


def _ensure_env(profile: str | None = None) -> WorkbenchConfig:
    global _BOOTSTRAPPED
    if not _BOOTSTRAPPED and not already_imported_ml_libs():
        cfg = bootstrap(profile=profile, create_dirs=True)
        _BOOTSTRAPPED = True
        return cfg
    _BOOTSTRAPPED = True
    return load_config(profile=profile, apply_env=True, create_dirs=True)


def _format_tuple(values: Sequence[int]) -> str:
    return "(" + ", ".join(str(int(v)) for v in values) + ")"


def inspect_tensor_layout(tensor: Any) -> dict[str, Any]:
    """Return logical shape, physical stride, offset, storage pointers, and contiguity flags."""
    import torch

    is_nchw = bool(tensor.is_contiguous(memory_format=torch.contiguous_format))
    is_nhwc = bool(tensor.ndim == 4 and tensor.is_contiguous(memory_format=torch.channels_last))
    if is_nhwc and not is_nchw:
        mem_fmt = "channels_last"
    elif is_nchw and is_nhwc:
        mem_fmt = "contiguous_nchw_and_channels_last"
    elif is_nchw:
        mem_fmt = "contiguous_nchw"
    else:
        mem_fmt = "non_contiguous"

    storage = tensor.untyped_storage()
    return {
        "shape": tuple(int(d) for d in tensor.shape),
        "stride": tuple(int(s) for s in tensor.stride()),
        "storage_offset": int(tensor.storage_offset()),
        "element_size": int(tensor.element_size()),
        "nbytes_logical": int(tensor.numel() * tensor.element_size()),
        "dtype": str(tensor.dtype).replace("torch.", ""),
        "device": str(tensor.device),
        "storage_data_ptr": int(storage.data_ptr()),
        "tensor_data_ptr": int(tensor.data_ptr()),
        "is_contiguous_nchw": is_nchw,
        "is_contiguous_channels_last": is_nhwc,
        "memory_format": mem_fmt,
    }


def shares_storage(tensor_a: Any, tensor_b: Any) -> bool:
    """Return True when two tensors reference the same underlying device storage buffer."""
    return (
        tensor_a.device == tensor_b.device
        and int(tensor_a.untyped_storage().data_ptr())
        == int(tensor_b.untyped_storage().data_ptr())
    )


def verify_strided_offset_formula(
    tensor: Any,
    sample_coords: Sequence[tuple[int, ...]] | None = None,
    max_checks: int = 16,
) -> dict[str, Any]:
    """Verify `(storage_offset + sum(i_k * stride_k)) * element_size` against storage contents."""
    import torch

    storage = tensor.untyped_storage()
    elem_size = int(tensor.element_size())
    offset = int(tensor.storage_offset())
    strides = tuple(int(s) for s in tensor.stride())
    shape = tuple(int(d) for d in tensor.shape)

    expected_base_ptr = int(storage.data_ptr()) + offset * elem_size
    base_ptr_match = int(tensor.data_ptr()) == expected_base_ptr

    if sample_coords is None:
        coords_list: list[tuple[int, ...]] = []
        if tensor.numel() > 0:
            coords_list.append(tuple(0 for _ in shape))
            coords_list.append(tuple(max(0, d - 1) for d in shape))
            coords_list.append(tuple(d // 2 for d in shape))
            rng = np.random.default_rng(42)
            target_count = min(int(max_checks), max(3, int(tensor.numel())))
            max_attempts = target_count * 4
            attempts = 0
            while len(coords_list) < target_count and attempts < max_attempts:
                attempts += 1
                pt = tuple(int(rng.integers(0, d)) for d in shape)
                if pt not in coords_list:
                    coords_list.append(pt)
    else:
        coords_list = [tuple(int(i) for i in c) for c in sample_coords]

    max_abs_error = 0.0
    examples: list[dict[str, Any]] = []
    all_match = base_ptr_match

    for coords in coords_list:
        elem_idx = offset + sum(i * s for i, s in zip(coords, strides))
        byte_offset = elem_idx * elem_size
        raw_scalar = torch.tensor([], dtype=tensor.dtype, device=tensor.device).set_(
            storage, elem_idx, (1,)
        )[0]
        indexed_val = tensor[coords]
        diff = float(torch.abs(raw_scalar.to(torch.float64) - indexed_val.to(torch.float64)).item())
        max_abs_error = max(max_abs_error, diff)
        matched = diff == 0.0
        if not matched:
            all_match = False
        if len(examples) < 3:
            examples.append(
                {
                    "coords": coords,
                    "elem_offset": elem_idx,
                    "byte_offset": byte_offset,
                    "indexed_val": float(indexed_val.item()),
                    "storage_val": float(raw_scalar.item()),
                    "matched": matched,
                }
            )

    return {
        "verified": bool(all_match),
        "base_ptr_match": bool(base_ptr_match),
        "num_checked": len(coords_list),
        "max_abs_error": max_abs_error,
        "examples": examples,
    }


def _make_noncontiguous_nchw(tensor: Any) -> Any:
    """Create a logically identical (N, C, H, W) tensor that is non-contiguous in NCHW and NHWC."""
    return tensor.transpose(2, 3).contiguous().transpose(2, 3)


def analyze_tensor_operations() -> list[dict[str, Any]]:
    """Part A: Inspect storage sharing, implicit/explicit copies, and errors across tensor ops."""
    _ensure_env()
    import torch

    base = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
    transposed = base.transpose(2, 3)
    permuted = base.permute(0, 2, 3, 1)
    sliced = base[:, 1:, 1:3, 2:]
    ch_last = base.to(memory_format=torch.channels_last)

    rows: list[dict[str, Any]] = []

    def _record(
        op_name: str,
        ref_tensor: Any,
        out_tensor: Any | None,
        note: str,
        error_type: str = "",
        error_message: str = "",
    ) -> None:
        if out_tensor is None:
            rows.append(
                {
                    "operation": op_name,
                    "shape": "",
                    "stride": "",
                    "storage_offset": "",
                    "memory_format": "error",
                    "is_contiguous_nchw": False,
                    "is_contiguous_channels_last": False,
                    "shares_storage": False,
                    "copy_occurred": False,
                    "offset_formula_verified": False,
                    "error_type": error_type,
                    "error_message": error_message,
                    "note": note,
                }
            )
            return
        info = inspect_tensor_layout(out_tensor)
        shared = shares_storage(ref_tensor, out_tensor)
        formula = verify_strided_offset_formula(out_tensor)
        rows.append(
            {
                "operation": op_name,
                "shape": _format_tuple(info["shape"]),
                "stride": _format_tuple(info["stride"]),
                "storage_offset": info["storage_offset"],
                "memory_format": info["memory_format"],
                "is_contiguous_nchw": info["is_contiguous_nchw"],
                "is_contiguous_channels_last": info["is_contiguous_channels_last"],
                "shares_storage": shared,
                "copy_occurred": not shared,
                "offset_formula_verified": formula["verified"],
                "error_type": error_type,
                "error_message": error_message,
                "note": note,
            }
        )

    _record("base_nchw", base, base, "Baseline contiguous NCHW tensor (2, 3, 4, 5).")
    _record("view_contiguous", base, base.view(2, 3, 20), "Zero-copy view on contiguous NCHW.")
    _record("transpose_hw", base, transposed, "Zero-copy H/W transpose; non-contiguous stride.")
    _record("permute_nhwc_view", base, permuted, "Zero-copy logical NHWC view; non-contiguous.")

    try:
        _ = transposed.view(-1)
        _record("view_noncontiguous_error", transposed, None, "Unexpectedly succeeded.")
    except RuntimeError as exc:
        _record(
            "view_noncontiguous_error",
            transposed,
            None,
            "view() rejects non-contiguous stride without explicit copy.",
            error_type=type(exc).__name__,
            error_message=str(exc),
        )

    _record(
        "reshape_contiguous",
        base,
        base.reshape(2, 60),
        "reshape() returns zero-copy view when stride is compatible.",
    )
    _record(
        "reshape_noncontiguous",
        transposed,
        transposed.reshape(2, 60),
        "reshape() performs an implicit copy when input is non-contiguous.",
    )
    _record(
        "contiguous_on_contiguous",
        base,
        base.contiguous(),
        "contiguous() is a zero-copy no-op on already contiguous NCHW.",
    )
    _record(
        "contiguous_on_noncontiguous",
        transposed,
        transposed.contiguous(),
        "contiguous() allocates new NCHW storage and copies elements.",
    )
    _record(
        "slice_offset",
        base,
        sliced,
        "Slicing produces zero-copy view with non-zero storage_offset.",
    )

    row_src = torch.arange(4, dtype=torch.float32).reshape(1, 4)
    expanded = row_src.expand(3, 4)
    exp_mut = row_src.clone().expand(3, 4)
    exp_mut[0, 1] = 99.0
    all_rows_mutated = bool((exp_mut[:, 1] == 99.0).all().item())
    inplace_add_err = ""
    try:
        exp_mut.add_(1.0)
    except RuntimeError as exc:
        inplace_add_err = str(exc)

    _record(
        "expand_stride_zero",
        row_src,
        expanded,
        (
            f"Zero-copy stride=0 broadcast; exp[0,1]=99 mutated all rows={all_rows_mutated}; "
            f"in-place add_() RuntimeError={bool(inplace_add_err)}"
        ),
        error_type="RuntimeError" if inplace_add_err else "",
        error_message=inplace_add_err,
    )
    _record(
        "to_channels_last",
        base,
        ch_last,
        "Preserves logical shape (2,3,4,5) with physical NHWC stride (HWC,1,WC,C).",
    )
    return rows


def _preprocess_pil_imagenet_batch(
    pil_images: Sequence[Image.Image],
    target_size: int = 224,
    resize_short: int = 256,
) -> Any:
    """Aspect-preserving short-side resize + center crop + ImageNet normalization -> NCHW float32."""
    import torch

    from cvwb.datasets.loaders import IMAGENET_MEAN, IMAGENET_STD

    tensors = []
    for img in pil_images:
        rgb = img.convert("RGB")
        w, h = rgb.size
        if h <= w:
            new_h = resize_short
            new_w = max(target_size, int(round(w * (resize_short / float(h)))))
        else:
            new_w = resize_short
            new_h = max(target_size, int(round(h * (resize_short / float(w)))))
        resized = rgb.resize((new_w, new_h), Image.Resampling.BILINEAR)
        left = (new_w - target_size) // 2
        top = (new_h - target_size) // 2
        cropped = resized.crop((left, top, left + target_size, top + target_size))
        arr = np.asarray(cropped, dtype=np.float32) / 255.0
        t = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        tensors.append(t)

    batch = torch.stack(tensors, dim=0)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    batch = (batch - mean) / std
    return batch.contiguous()


def trace_imagenette_rgb_pipeline(
    max_images: int = 32,
    data_root: Path | str | None = None,
    seed: int = 42,
    allow_synthetic_fallback: bool = False,
) -> tuple[list[dict[str, Any]], Any, list[int], dict[str, Any]]:
    """Part B: Trace real Imagenette 320 RGB images from PIL -> NumPy -> NCHW vs Channels Last."""
    _ensure_env()
    import torch

    from cvwb.datasets.loaders import LocalImagenetteDataset

    pil_images: list[Image.Image] = []
    targets: list[int] = []
    source_desc = "imagenette_320_val"

    try:
        ds = LocalImagenetteDataset(
            data_root=data_root,
            split="val",
            max_samples=int(max_images),
            label_mode="imagenet1k",
            seed=int(seed),
        )
        for idx in range(len(ds)):
            img, lbl = ds[idx]
            pil_images.append(img)
            targets.append(int(lbl))
        sample_info = {
            "source": source_desc,
            "num_images": len(pil_images),
            "first_image_size_wh": pil_images[0].size,
            "first_label_name": ds.samples[0]["label_name"],
            "first_imagenet_idx": int(targets[0]),
        }
    except FileNotFoundError:
        if not allow_synthetic_fallback:
            raise
        rng = np.random.default_rng(int(seed))
        source_desc = "synthetic_rgb_fallback"
        for idx in range(int(max_images)):
            arr = rng.integers(0, 256, size=(320, 420, 3), dtype=np.uint8)
            pil_images.append(Image.fromarray(arr, mode="RGB"))
            targets.append(idx % 10)
        sample_info = {
            "source": source_desc,
            "num_images": len(pil_images),
            "first_image_size_wh": (420, 320),
            "first_label_name": "synthetic",
            "first_imagenet_idx": 0,
        }

    first_np = np.array(pil_images[0], dtype=np.uint8, copy=True, order="C")
    np_ptr = int(first_np.__array_interface__["data"][0])
    t_hwc = torch.from_numpy(first_np)
    t_chw_view = t_hwc.permute(2, 0, 1)
    t_chw_contig = t_chw_view.contiguous()

    batch_nchw = _preprocess_pil_imagenet_batch(pil_images)
    batch_nhwc = batch_nchw.to(memory_format=torch.channels_last)
    batch_noncontig = _make_noncontiguous_nchw(batch_nchw)

    rows: list[dict[str, Any]] = []

    def _add_stage(
        stage: str,
        tensor: Any | None,
        shared_with_prev: bool,
        copy_occurred: bool,
        note: str,
    ) -> None:
        if tensor is None:
            rows.append(
                {
                    "stage": stage,
                    "shape": _format_tuple(first_np.shape),
                    "stride": _format_tuple(tuple(s // first_np.itemsize for s in first_np.strides)),
                    "dtype": str(first_np.dtype),
                    "memory_format": "numpy_c_hwc",
                    "shares_prev_storage": False,
                    "copy_occurred": True,
                    "data_ptr_matches_numpy": True,
                    "note": note,
                }
            )
            return
        info = inspect_tensor_layout(tensor)
        rows.append(
            {
                "stage": stage,
                "shape": _format_tuple(info["shape"]),
                "stride": _format_tuple(info["stride"]),
                "dtype": info["dtype"],
                "memory_format": info["memory_format"],
                "shares_prev_storage": shared_with_prev,
                "copy_occurred": copy_occurred,
                "data_ptr_matches_numpy": int(info["tensor_data_ptr"]) == np_ptr,
                "note": note,
            }
        )

    _add_stage(
        "1_pil_to_numpy_hwc_uint8",
        None,
        False,
        True,
        f"Decoded {source_desc} RGB image into contiguous C-order HWC NumPy buffer.",
    )
    _add_stage(
        "2_torch_from_numpy_hwc",
        t_hwc,
        int(t_hwc.data_ptr()) == np_ptr,
        int(t_hwc.data_ptr()) != np_ptr,
        "Zero-copy bridge sharing CPU memory directly with NumPy array.",
    )
    _add_stage(
        "3_permute_2_0_1_chw_view",
        t_chw_view,
        shares_storage(t_hwc, t_chw_view),
        not shares_storage(t_hwc, t_chw_view),
        "Logical CHW view without copy; stride (1, W*3, 3) is non-contiguous in CHW.",
    )
    _add_stage(
        "4_contiguous_chw_copy",
        t_chw_contig,
        shares_storage(t_chw_view, t_chw_contig),
        not shares_storage(t_chw_view, t_chw_contig),
        "Explicit copy packing pixels into contiguous CHW stride (H*W, W, 1).",
    )
    _add_stage(
        "5_batch_nchw_float32",
        batch_nchw,
        False,
        True,
        f"Preprocessed {len(pil_images)} Imagenette images into contiguous NCHW (N,3,224,224).",
    )
    _add_stage(
        "6_batch_channels_last",
        batch_nhwc,
        shares_storage(batch_nchw, batch_nhwc),
        not shares_storage(batch_nchw, batch_nhwc),
        "Logical (N,3,224,224) preserved with physical NHWC stride (HWC, 1, WC, C).",
    )
    _add_stage(
        "7_batch_noncontiguous_nchw",
        batch_noncontig,
        False,
        True,
        "Logically identical (N,3,224,224) with transposed H/W stride (neither NCHW nor NHWC).",
    )

    return rows, batch_nchw, targets, sample_info


def _benchmark_op_row(
    *,
    category: str,
    op_name: str,
    layout_variant: str,
    device: str,
    dtype_str: str,
    sample_tensor: Any,
    fn: Any,
    ref_output: Any | None,
    batch_size: int,
    warmup_iters: int,
    measure_iters: int,
    atol: float,
    rtol: float,
    note: str = "",
) -> tuple[dict[str, Any], Any]:
    import torch
    from tools.benchmark.runner import measure_latency_and_vram

    with torch.no_grad():
        probe_out = fn()
        if device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
        timing = measure_latency_and_vram(
            fn,
            device=device,
            batch_size=batch_size,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            check_finite=True,
        )

    if ref_output is not None:
        a = probe_out.detach().to(device="cpu", dtype=torch.float32)
        b = ref_output.detach().to(device="cpu", dtype=torch.float32)
        max_abs_diff = float(torch.max(torch.abs(a - b)).item())
        allclose_ok = bool(torch.allclose(a, b, atol=atol, rtol=rtol))
    else:
        max_abs_diff = 0.0
        allclose_ok = True

    info = inspect_tensor_layout(sample_tensor)
    row = {
        "category": category,
        "op_name": op_name,
        "layout_variant": layout_variant,
        "device": device,
        "dtype": dtype_str,
        "shape": _format_tuple(info["shape"]),
        "stride": _format_tuple(info["stride"]),
        "memory_format": info["memory_format"],
        "warmup_iters": int(warmup_iters),
        "measure_iters": int(measure_iters),
        "gpu_mean_ms": timing["latency_mean_ms"],
        "gpu_p50_ms": timing["latency_p50_ms"],
        "gpu_p95_ms": timing["latency_p95_ms"],
        "gpu_p99_ms": timing["latency_p99_ms"],
        "e2e_mean_ms": timing["e2e_mean_ms"],
        "e2e_p50_ms": timing["e2e_p50_ms"],
        "e2e_p95_ms": timing["e2e_p95_ms"],
        "e2e_p99_ms": timing["e2e_p99_ms"],
        "peak_vram_mb": timing["peak_vram_mb"],
        "max_abs_diff": round(max_abs_diff, 7),
        "allclose_ok": allclose_ok,
        "note": note,
    }
    return row, probe_out


def run_operator_layout_benchmarks(
    real_batch_nchw: Any,
    device: str,
    dtypes: Sequence[str] = ("float32",),
    warmup_iters: int = 20,
    measure_iters: int = 100,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Part C: Benchmark conversion cost, element-wise, reduction, matmul, and Conv2d layouts."""
    _ensure_env()
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from cvwb.datasets.loaders import seed_everything
    from tools.benchmark.runner import cleanup_model_memory

    seed_everything(seed)
    rows: list[dict[str, Any]] = []
    batch_n = int(real_batch_nchw.shape[0])

    for dtype_str in dtypes:
        if dtype_str == "float16" and not device.startswith("cuda"):
            continue
        torch_dtype = torch.float16 if dtype_str == "float16" else torch.float32
        atol = 2e-2 if dtype_str == "float16" else 2e-3
        rtol = 2e-2 if dtype_str == "float16" else 1e-3

        cleanup_model_memory(None, device=device)

        x_rgb_nchw = real_batch_nchw.to(device=device, dtype=torch_dtype).contiguous()
        x_rgb_nhwc = x_rgb_nchw.to(memory_format=torch.channels_last)
        x_rgb_noncontig = _make_noncontiguous_nchw(x_rgb_nchw)

        x_feat_nchw = torch.randn(
            (batch_n, 64, 56, 56), device=device, dtype=torch_dtype
        ).contiguous()
        x_feat_nhwc = x_feat_nchw.to(memory_format=torch.channels_last)
        x_feat_noncontig = _make_noncontiguous_nchw(x_feat_nchw)

        for shape_tag, t_nchw, t_nhwc, t_nc in (
            ("rgb_3x224x224", x_rgb_nchw, x_rgb_nhwc, x_rgb_noncontig),
            ("feat_64x56x56", x_feat_nchw, x_feat_nhwc, x_feat_noncontig),
        ):
            r1, _ = _benchmark_op_row(
                category="conversion",
                op_name=f"convert_{shape_tag}",
                layout_variant="noncontig_to_contiguous",
                device=device,
                dtype_str=dtype_str,
                sample_tensor=t_nc,
                fn=lambda t=t_nc: t.contiguous(),
                ref_output=t_nchw,
                batch_size=batch_n,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                atol=1e-5,
                rtol=1e-5,
                note="Explicit copy from transposed H/W stride to contiguous NCHW.",
            )
            rows.append(r1)

            r2, _ = _benchmark_op_row(
                category="conversion",
                op_name=f"convert_{shape_tag}",
                layout_variant="nchw_to_channels_last",
                device=device,
                dtype_str=dtype_str,
                sample_tensor=t_nchw,
                fn=lambda t=t_nchw: t.to(memory_format=torch.channels_last),
                ref_output=t_nchw,
                batch_size=batch_n,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                atol=1e-5,
                rtol=1e-5,
                note="NCHW -> Channels Last physical memory permutation copy.",
            )
            rows.append(r2)

            r3, _ = _benchmark_op_row(
                category="conversion",
                op_name=f"convert_{shape_tag}",
                layout_variant="channels_last_to_nchw",
                device=device,
                dtype_str=dtype_str,
                sample_tensor=t_nhwc,
                fn=lambda t=t_nhwc: t.contiguous(),
                ref_output=t_nchw,
                batch_size=batch_n,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                atol=1e-5,
                rtol=1e-5,
                note="Channels Last -> NCHW contiguous physical memory permutation copy.",
            )
            rows.append(r3)

        def _ew_fn(t: Any) -> Any:
            return F.relu(t * 1.5 + 0.5)

        ew_ref_row, ew_ref = _benchmark_op_row(
            category="elementwise",
            op_name="affine_relu_64x56x56",
            layout_variant="nchw_contiguous",
            device=device,
            dtype_str=dtype_str,
            sample_tensor=x_feat_nchw,
            fn=lambda: _ew_fn(x_feat_nchw),
            ref_output=None,
            batch_size=batch_n,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            atol=atol,
            rtol=rtol,
            note="Memory-bandwidth-bound elementwise on contiguous NCHW.",
        )
        rows.append(ew_ref_row)

        for variant, tensor, note in (
            ("nchw_noncontiguous", x_feat_noncontig, "Strided non-contiguous H/W read/write."),
            ("channels_last", x_feat_nhwc, "Contiguous physical NHWC memory access."),
        ):
            row, _ = _benchmark_op_row(
                category="elementwise",
                op_name="affine_relu_64x56x56",
                layout_variant=variant,
                device=device,
                dtype_str=dtype_str,
                sample_tensor=tensor,
                fn=lambda t=tensor: _ew_fn(t),
                ref_output=ew_ref,
                batch_size=batch_n,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                atol=atol,
                rtol=rtol,
                note=note,
            )
            rows.append(row)

        red_d3, _ = _benchmark_op_row(
            category="reduction",
            op_name="sum_64x56x56",
            layout_variant="nchw_sum_dim3_stride1",
            device=device,
            dtype_str=dtype_str,
            sample_tensor=x_feat_nchw,
            fn=lambda: x_feat_nchw.sum(dim=3),
            ref_output=None,
            batch_size=batch_n,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            atol=atol,
            rtol=rtol,
            note="Reduction along innermost contiguous axis (stride=1).",
        )
        rows.append(red_d3)

        red_d2, _ = _benchmark_op_row(
            category="reduction",
            op_name="sum_64x56x56",
            layout_variant="nchw_sum_dim2_stride56",
            device=device,
            dtype_str=dtype_str,
            sample_tensor=x_feat_nchw,
            fn=lambda: x_feat_nchw.sum(dim=2),
            ref_output=None,
            batch_size=batch_n,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            atol=atol,
            rtol=rtol,
            note="Reduction along strided H axis (stride=56).",
        )
        rows.append(red_d2)

        red_d1_nchw, red_d1_ref = _benchmark_op_row(
            category="reduction",
            op_name="sum_64x56x56",
            layout_variant="nchw_sum_dim1_stride3136",
            device=device,
            dtype_str=dtype_str,
            sample_tensor=x_feat_nchw,
            fn=lambda: x_feat_nchw.sum(dim=1),
            ref_output=None,
            batch_size=batch_n,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            atol=atol,
            rtol=rtol,
            note="Reduction across channels in NCHW (stride=H*W=3136).",
        )
        rows.append(red_d1_nchw)

        red_d1_nhwc, _ = _benchmark_op_row(
            category="reduction",
            op_name="sum_64x56x56",
            layout_variant="channels_last_sum_dim1_stride1",
            device=device,
            dtype_str=dtype_str,
            sample_tensor=x_feat_nhwc,
            fn=lambda: x_feat_nhwc.sum(dim=1),
            ref_output=red_d1_ref,
            batch_size=batch_n,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            atol=max(atol, 5e-2 if dtype_str == "float16" else 1e-3),
            rtol=rtol,
            note="Same channel reduction in Channels Last where channel stride=1.",
        )
        rows.append(red_d1_nhwc)

        mat_a = torch.randn((512, 1024), device=device, dtype=torch_dtype).contiguous()
        mat_b_src = torch.randn((512, 1024), device=device, dtype=torch_dtype).contiguous()
        mat_b_t = mat_b_src.t()
        mat_b_contig = mat_b_t.contiguous()

        mm_ref_row, mm_ref = _benchmark_op_row(
            category="matmul",
            op_name="matmul_512x1024x512",
            layout_variant="contiguous_ab",
            device=device,
            dtype_str=dtype_str,
            sample_tensor=mat_b_contig,
            fn=lambda: mat_a @ mat_b_contig,
            ref_output=None,
            batch_size=1,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            atol=atol,
            rtol=rtol,
            note="Both operands contiguous row-major.",
        )
        rows.append(mm_ref_row)

        mm_t_row, _ = _benchmark_op_row(
            category="matmul",
            op_name="matmul_512x1024x512",
            layout_variant="transposed_view_zero_copy",
            device=device,
            dtype_str=dtype_str,
            sample_tensor=mat_b_t,
            fn=lambda: mat_a @ mat_b_t,
            ref_output=mm_ref,
            batch_size=1,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            atol=max(atol, 5e-2 if dtype_str == "float16" else 1e-2),
            rtol=rtol,
            note="BLAS/cuBLAS handles transposed stride natively via transB flag (no copy).",
        )
        rows.append(mm_t_row)

        mm_copy_row, _ = _benchmark_op_row(
            category="matmul",
            op_name="matmul_512x1024x512",
            layout_variant="transposed_copy_plus_compute",
            device=device,
            dtype_str=dtype_str,
            sample_tensor=mat_b_t,
            fn=lambda: mat_a @ mat_b_t.contiguous(),
            ref_output=mm_ref,
            batch_size=1,
            warmup_iters=warmup_iters,
            measure_iters=measure_iters,
            atol=max(atol, 5e-2 if dtype_str == "float16" else 1e-2),
            rtol=rtol,
            note="Unnecessary .contiguous() copy on transposed B before GEMM.",
        )
        rows.append(mm_copy_row)

        conv_configs = [
            (
                "conv2d_64x64_k3",
                nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1, bias=False),
                x_feat_nchw,
                x_feat_noncontig,
                x_feat_nhwc,
            ),
            (
                "conv2d_stem_3x64_k7",
                nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False),
                x_rgb_nchw,
                x_rgb_noncontig,
                x_rgb_nhwc,
            ),
        ]

        for op_tag, conv_nchw, inp_nchw, inp_nc, inp_nhwc in conv_configs:
            conv_nchw = conv_nchw.to(device=device, dtype=torch_dtype).eval()
            conv_nhwc = nn.Conv2d(
                conv_nchw.in_channels,
                conv_nchw.out_channels,
                kernel_size=conv_nchw.kernel_size,
                stride=conv_nchw.stride,
                padding=conv_nchw.padding,
                bias=False,
            ).to(device=device, dtype=torch_dtype).eval()
            with torch.no_grad():
                conv_nhwc.weight.copy_(conv_nchw.weight)
            conv_nhwc = conv_nhwc.to(memory_format=torch.channels_last)

            c_ref_row, c_ref = _benchmark_op_row(
                category="conv2d",
                op_name=op_tag,
                layout_variant="nchw_contiguous",
                device=device,
                dtype_str=dtype_str,
                sample_tensor=inp_nchw,
                fn=lambda m=conv_nchw, x=inp_nchw: m(x),
                ref_output=None,
                batch_size=batch_n,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                atol=atol,
                rtol=rtol,
                note="Standard contiguous NCHW weights and input.",
            )
            rows.append(c_ref_row)

            c_nc_row, _ = _benchmark_op_row(
                category="conv2d",
                op_name=op_tag,
                layout_variant="nchw_noncontiguous",
                device=device,
                dtype_str=dtype_str,
                sample_tensor=inp_nc,
                fn=lambda m=conv_nchw, x=inp_nc: m(x),
                ref_output=c_ref,
                batch_size=batch_n,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                atol=atol,
                rtol=rtol,
                note="Non-contiguous H/W input forces internal contiguity handling.",
            )
            rows.append(c_nc_row)

            c_nhwc_row, _ = _benchmark_op_row(
                category="conv2d",
                op_name=op_tag,
                layout_variant="channels_last_compute_only",
                device=device,
                dtype_str=dtype_str,
                sample_tensor=inp_nhwc,
                fn=lambda m=conv_nhwc, x=inp_nhwc: m(x),
                ref_output=c_ref,
                batch_size=batch_n,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                atol=atol,
                rtol=rtol,
                note="Pre-converted Channels Last model and input (pure compute).",
            )
            rows.append(c_nhwc_row)

            c_conv_plus_row, _ = _benchmark_op_row(
                category="conv2d",
                op_name=op_tag,
                layout_variant="channels_last_convert_plus_compute",
                device=device,
                dtype_str=dtype_str,
                sample_tensor=inp_nchw,
                fn=lambda m=conv_nhwc, x=inp_nchw: m(x.to(memory_format=torch.channels_last)),
                ref_output=c_ref,
                batch_size=batch_n,
                warmup_iters=warmup_iters,
                measure_iters=measure_iters,
                atol=atol,
                rtol=rtol,
                note="Includes per-call NCHW -> Channels Last conversion overhead.",
            )
            rows.append(c_conv_plus_row)

        cleanup_model_memory(None, device=device)

    return rows


def run_resnet18_layout_benchmarks(
    real_batch_nchw: Any,
    targets: Sequence[int],
    device: str,
    precisions: Sequence[str] = ("fp32", "fp16"),
    batch_sizes: Sequence[int] = (1, 32),
    warmup_iters: int = 20,
    measure_iters: int = 100,
    pretrained: bool = True,
) -> list[dict[str, Any]]:
    """Part D: Benchmark pretrained ResNet-18 across NCHW, non-contiguous, and Channels Last."""
    _ensure_env()
    import contextlib
    import torch

    from cvwb.models import load_model
    from tools.benchmark.runner import cleanup_model_memory, measure_latency_and_vram

    rows: list[dict[str, Any]] = []
    use_cuda = device.startswith("cuda") and torch.cuda.is_available()

    for bs in batch_sizes:
        eff_bs = min(int(bs), int(real_batch_nchw.shape[0]))
        x_cpu = real_batch_nchw[:eff_bs].contiguous()
        y_gt = [int(v) for v in targets[:eff_bs]]

        ref_logits_fp32: Any | None = None
        ref_top1_fp32: np.ndarray | None = None

        for prec in precisions:
            if prec == "fp16" and not use_cuda:
                continue

            cleanup_model_memory(None, device=device)
            adapter = load_model("resnet18", device=device, precision=prec, pretrained=pretrained)
            try:
                model_nchw = adapter.nn_module.eval()
                x_nchw = x_cpu.to(device=device, dtype=torch.float32).contiguous()
                x_noncontig = _make_noncontiguous_nchw(x_nchw)
                x_nhwc = x_nchw.to(memory_format=torch.channels_last)

                amp_ctx = (
                    (lambda: torch.amp.autocast("cuda", dtype=torch.float16))
                    if (prec == "fp16" and use_cuda)
                    else contextlib.nullcontext
                )

                conv_timing = measure_latency_and_vram(
                    lambda: x_nchw.to(memory_format=torch.channels_last),
                    device=device,
                    batch_size=eff_bs,
                    warmup_iters=warmup_iters,
                    measure_iters=measure_iters,
                    check_finite=True,
                )

                def _eval_variant(
                    variant_name: str,
                    model_obj: Any,
                    sample_in: Any,
                    run_fn: Any,
                    conv_included: bool,
                ) -> None:
                    nonlocal ref_logits_fp32, ref_top1_fp32
                    with torch.no_grad():
                        with amp_ctx():
                            probe = run_fn().detach().to(device="cpu", dtype=torch.float32)
                        if use_cuda:
                            torch.cuda.synchronize()

                        def _timed() -> Any:
                            with torch.no_grad(), amp_ctx():
                                return run_fn()

                        timing = measure_latency_and_vram(
                            _timed,
                            device=device,
                            batch_size=eff_bs,
                            warmup_iters=warmup_iters,
                            measure_iters=measure_iters,
                            check_finite=True,
                        )

                    if ref_logits_fp32 is None and prec == "fp32" and variant_name == "nchw_contiguous":
                        ref_logits_fp32 = probe
                        ref_top1_fp32 = torch.argmax(probe, dim=-1).numpy()

                    pred_top1 = torch.argmax(probe, dim=-1).numpy()
                    if ref_logits_fp32 is not None and ref_top1_fp32 is not None:
                        max_logit_diff = float(torch.max(torch.abs(probe - ref_logits_fp32)).item())
                        top1_match_rate = float(np.mean(pred_top1 == ref_top1_fp32))
                    else:
                        max_logit_diff = 0.0
                        top1_match_rate = 1.0

                    gt_acc = float(np.mean([int(p) == int(g) for p, g in zip(pred_top1, y_gt)]))
                    info = inspect_tensor_layout(sample_in)

                    rows.append(
                        {
                            "model_name": "resnet18",
                            "device": device,
                            "precision": prec,
                            "batch_size": eff_bs,
                            "layout_variant": variant_name,
                            "input_shape": _format_tuple(info["shape"]),
                            "input_stride": _format_tuple(info["stride"]),
                            "memory_format": info["memory_format"],
                            "warmup_iters": int(warmup_iters),
                            "measure_iters": int(measure_iters),
                            "conversion_p50_ms": conv_timing["latency_p50_ms"] if conv_included else 0.0,
                            "conversion_p95_ms": conv_timing["latency_p95_ms"] if conv_included else 0.0,
                            "gpu_mean_ms": timing["latency_mean_ms"],
                            "gpu_p50_ms": timing["latency_p50_ms"],
                            "gpu_p95_ms": timing["latency_p95_ms"],
                            "gpu_p99_ms": timing["latency_p99_ms"],
                            "e2e_mean_ms": timing["e2e_mean_ms"],
                            "e2e_p50_ms": timing["e2e_p50_ms"],
                            "e2e_p95_ms": timing["e2e_p95_ms"],
                            "e2e_p99_ms": timing["e2e_p99_ms"],
                            "fps_gpu": timing["fps"],
                            "fps_e2e": round((1000.0 / max(timing["e2e_mean_ms"], 1e-9)) * eff_bs, 3),
                            "peak_vram_mb": timing["peak_vram_mb"],
                            "max_logit_diff_vs_nchw_fp32": round(max_logit_diff, 6),
                            "top1_match_rate_vs_nchw_fp32": round(top1_match_rate, 4),
                            "gt_top1_acc": round(gt_acc, 4),
                        }
                    )

                _eval_variant("nchw_contiguous", model_nchw, x_nchw, lambda: model_nchw(x_nchw), False)
                _eval_variant(
                    "nchw_noncontiguous_input",
                    model_nchw,
                    x_noncontig,
                    lambda: model_nchw(x_noncontig),
                    False,
                )

                model_nhwc = model_nchw.to(memory_format=torch.channels_last)
                _eval_variant(
                    "channels_last_compute_only",
                    model_nhwc,
                    x_nhwc,
                    lambda: model_nhwc(x_nhwc),
                    False,
                )
                _eval_variant(
                    "channels_last_convert_plus_compute",
                    model_nhwc,
                    x_nchw,
                    lambda: model_nhwc(x_nchw.to(memory_format=torch.channels_last)),
                    True,
                )
            finally:
                cleanup_model_memory(adapter, device=device)

    return rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return path
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    return path


def _new_agg_figure(figsize: tuple[float, float], dpi: int = 130) -> Any:
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    fig = Figure(figsize=figsize, dpi=dpi)
    FigureCanvasAgg(fig)
    return fig


def plot_conversion_vs_conv2d(
    part_c_rows: Sequence[Mapping[str, Any]],
    save_path: Path,
) -> Any:
    """Plot Fig 01: Layout conversion cost vs Conv2d compute time across FP32 & FP16."""
    cuda_rows = [r for r in part_c_rows if str(r["device"]).startswith("cuda")]
    target_rows = cuda_rows if cuda_rows else list(part_c_rows)
    device_label = str(target_rows[0]["device"]).upper() if target_rows else "CPU"
    dtypes = list(dict.fromkeys(str(r["dtype"]) for r in target_rows))

    fig = _new_agg_figure((6.2 * max(len(dtypes), 1), 4.8))
    for idx, dt in enumerate(dtypes, start=1):
        ax = fig.add_subplot(1, len(dtypes), idx)
        sub = [r for r in target_rows if str(r["dtype"]) == dt]

        def _get_p50(cat: str, op: str, var: str) -> float:
            for r in sub:
                if r["category"] == cat and r["op_name"] == op and r["layout_variant"] == var:
                    return float(r["gpu_p50_ms"])
            return 0.0

        def _get_p99(cat: str, op: str, var: str) -> float:
            for r in sub:
                if r["category"] == cat and r["op_name"] == op and r["layout_variant"] == var:
                    return float(r["gpu_p99_ms"])
            return 0.0

        labels = [
            "Convert\nNCHW->NHWC\n(64x56x56)",
            "Conv 3x3\nNCHW",
            "Conv 3x3\nNHWC\n(Compute)",
            "Conv 3x3\nNHWC\n(Conv+Comp)",
            "Conv 7x7 Stem\nNCHW",
            "Conv 7x7 Stem\nNHWC\n(Compute)",
            "Conv 7x7 Stem\nNHWC\n(Conv+Comp)",
        ]
        keys = [
            ("conversion", "convert_feat_64x56x56", "nchw_to_channels_last"),
            ("conv2d", "conv2d_64x64_k3", "nchw_contiguous"),
            ("conv2d", "conv2d_64x64_k3", "channels_last_compute_only"),
            ("conv2d", "conv2d_64x64_k3", "channels_last_convert_plus_compute"),
            ("conv2d", "conv2d_stem_3x64_k7", "nchw_contiguous"),
            ("conv2d", "conv2d_stem_3x64_k7", "channels_last_compute_only"),
            ("conv2d", "conv2d_stem_3x64_k7", "channels_last_convert_plus_compute"),
        ]
        p50 = [_get_p50(*k) for k in keys]
        p99 = [_get_p99(*k) for k in keys]
        colors = ["#f59e0b", "#2563eb", "#10b981", "#059669", "#3b82f6", "#14b8a6", "#0f766e"]

        x = np.arange(len(labels))
        bars = ax.bar(x, p50, color=colors, alpha=0.88)
        yerr_hi = [max(0.0, hi - mid) for mid, hi in zip(p50, p99)]
        ax.errorbar(x, p50, yerr=[np.zeros_like(yerr_hi), yerr_hi], fmt="none", ecolor="#1e293b", capsize=3)
        for bar, val in zip(bars, p50):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )
        ax.set_title(f"{device_label} {dt.upper()} (P50 bars, P99 cap)", fontsize=10)
        ax.set_ylabel("Latency (ms, lower is better)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5, rotation=22, ha="right")
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)

    fig.suptitle("Layout Conversion Cost vs Conv2d Compute Latency", fontsize=11.5)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_operator_layout_comparison(
    part_c_rows: Sequence[Mapping[str, Any]],
    save_path: Path,
) -> Any:
    """Plot Fig 02: Element-wise, Reduction, MatMul, and Conv2d layout comparison."""
    cuda_fp32 = [r for r in part_c_rows if str(r["device"]).startswith("cuda") and r["dtype"] == "float32"]
    target_rows = cuda_fp32 if cuda_fp32 else [r for r in part_c_rows if r["dtype"] == "float32"]
    device_label = str(target_rows[0]["device"]).upper() if target_rows else "CPU"

    panels = [
        ("elementwise", "Element-wise (ReLU Affine)"),
        ("reduction", "Reduction (Sum by Axis)"),
        ("matmul", "MatMul (512x1024 @ 1024x512)"),
        ("conv2d", "Conv2d (3x3 & 7x7 Stem)"),
    ]
    fig = _new_agg_figure((13.0, 8.2))
    for idx, (cat, subtitle) in enumerate(panels, start=1):
        ax = fig.add_subplot(2, 2, idx)
        sub = [r for r in target_rows if r["category"] == cat]
        if not sub:
            ax.set_title(f"{subtitle} (no data)")
            continue
        labels = [
            f"{r['op_name'].replace('conv2d_', '')}\n{r['layout_variant']}"
            if cat == "conv2d"
            else str(r["layout_variant"])
            for r in sub
        ]
        p50 = [float(r["gpu_p50_ms"]) for r in sub]
        p95 = [float(r["gpu_p95_ms"]) for r in sub]
        x = np.arange(len(labels))
        bars = ax.bar(x, p50, color="#2563eb", alpha=0.85, label="P50")
        ax.scatter(x, p95, color="#dc2626", zorder=4, s=26, label="P95")
        for bar, val in zip(bars, p50):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                val,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.2,
            )
        ax.set_title(subtitle, fontsize=10)
        ax.set_ylabel("Latency (ms)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=7.5, rotation=24, ha="right")
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)
        if idx == 1:
            ax.legend(fontsize=8)

    fig.suptitle(f"Operator Sensitivity to Tensor Memory Layout ({device_label} FP32)", fontsize=11.5)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def plot_resnet18_gpu_vs_e2e(
    part_d_rows: Sequence[Mapping[str, Any]],
    save_path: Path,
) -> Any:
    """Plot Fig 03: Pretrained ResNet-18 GPU Event vs End-to-End latency across layouts."""
    cuda_rows = [r for r in part_d_rows if str(r["device"]).startswith("cuda")]
    target_rows = cuda_rows if cuda_rows else list(part_d_rows)
    device_label = str(target_rows[0]["device"]).upper() if target_rows else "CPU"

    groups = list(dict.fromkeys((int(r["batch_size"]), str(r["precision"])) for r in target_rows))
    ncols = min(2, max(len(groups), 1))
    nrows = int(np.ceil(max(len(groups), 1) / ncols))
    fig = _new_agg_figure((6.4 * ncols, 4.1 * nrows))

    short_names = {
        "nchw_contiguous": "NCHW\nContig",
        "nchw_noncontiguous_input": "NCHW\nNonContig",
        "channels_last_compute_only": "NHWC\nCompute",
        "channels_last_convert_plus_compute": "NHWC\nConv+Comp",
    }

    for idx, (bs, prec) in enumerate(groups, start=1):
        ax = fig.add_subplot(nrows, ncols, idx)
        sub = [r for r in target_rows if int(r["batch_size"]) == bs and str(r["precision"]) == prec]
        labels = [short_names.get(str(r["layout_variant"]), str(r["layout_variant"])) for r in sub]
        gpu_p50 = [float(r["gpu_p50_ms"]) for r in sub]
        e2e_p50 = [float(r["e2e_p50_ms"]) for r in sub]
        x = np.arange(len(labels))
        w = 0.36

        b1 = ax.bar(x - w / 2.0, gpu_p50, width=w, color="#2563eb", alpha=0.88, label="GPU Kernel P50 (CUDA Event)")
        b2 = ax.bar(x + w / 2.0, e2e_p50, width=w, color="#f97316", alpha=0.88, label="End-to-End P50 (perf_counter)")
        for bar, val in zip(b1, gpu_p50):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2)
        for bar, val in zip(b2, e2e_p50):
            ax.text(bar.get_x() + bar.get_width() / 2.0, val, f"{val:.2f}", ha="center", va="bottom", fontsize=7.2)

        ax.set_title(f"ResNet-18 | {device_label} {prec.upper()} | batch_size={bs}", fontsize=10)
        ax.set_ylabel("Latency (ms, lower is better)")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8)
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)
        if idx == 1:
            ax.legend(fontsize=7.8)

    fig.suptitle("ResNet-18 Inference: GPU Kernel Time vs End-to-End Wall-Clock Time", fontsize=11.5)
    fig.tight_layout()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    return fig


def run_experiment_01_01(
    device: str = "auto",
    include_cpu: bool = False,
    batch_size: int = 32,
    gpu_warmup: int = 20,
    gpu_iters: int = 100,
    cpu_warmup: int = 5,
    cpu_iters: int = 30,
    output_dir: Path | str | None = None,
    pretrained: bool = True,
    allow_synthetic_fallback: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute Parts A-D, save CSV/JSON/PNG artifacts under runs/, and return summary dict."""
    cfg = _ensure_env()
    from tools.benchmark.runner import collect_environment_metadata

    resolved_device = resolve_device(device)
    out_root = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else (cfg.paths.runs_root / DEFAULT_SUBDIR).resolve()
    )
    out_root.mkdir(parents=True, exist_ok=True)

    env_meta = collect_environment_metadata(device=resolved_device)
    env_meta["seed"] = int(seed)
    env_meta["batch_size"] = int(batch_size)
    env_meta["gpu_warmup_iters"] = int(gpu_warmup)
    env_meta["gpu_measure_iters"] = int(gpu_iters)
    env_meta["cpu_warmup_iters"] = int(cpu_warmup)
    env_meta["cpu_measure_iters"] = int(cpu_iters)

    part_a_rows = analyze_tensor_operations()
    part_b_rows, real_batch, targets, sample_info = trace_imagenette_rgb_pipeline(
        max_images=int(batch_size),
        seed=int(seed),
        allow_synthetic_fallback=allow_synthetic_fallback,
    )
    env_meta["dataset_sample_info"] = sample_info

    part_c_rows: list[dict[str, Any]] = []
    part_d_rows: list[dict[str, Any]] = []

    if resolved_device.startswith("cuda"):
        part_c_rows.extend(
            run_operator_layout_benchmarks(
                real_batch_nchw=real_batch,
                device=resolved_device,
                dtypes=("float32", "float16"),
                warmup_iters=int(gpu_warmup),
                measure_iters=int(gpu_iters),
                seed=int(seed),
            )
        )
        part_d_rows.extend(
            run_resnet18_layout_benchmarks(
                real_batch_nchw=real_batch,
                targets=targets,
                device=resolved_device,
                precisions=("fp32", "fp16"),
                batch_sizes=(1, int(batch_size)),
                warmup_iters=int(gpu_warmup),
                measure_iters=int(gpu_iters),
                pretrained=pretrained,
            )
        )

    if include_cpu or resolved_device == "cpu":
        cpu_batch_n = min(8, int(real_batch.shape[0]))
        part_c_rows.extend(
            run_operator_layout_benchmarks(
                real_batch_nchw=real_batch[:cpu_batch_n],
                device="cpu",
                dtypes=("float32",),
                warmup_iters=int(cpu_warmup),
                measure_iters=int(cpu_iters),
                seed=int(seed),
            )
        )
        part_d_rows.extend(
            run_resnet18_layout_benchmarks(
                real_batch_nchw=real_batch,
                targets=targets,
                device="cpu",
                precisions=("fp32",),
                batch_sizes=(1,),
                warmup_iters=int(cpu_warmup),
                measure_iters=int(cpu_iters),
                pretrained=pretrained,
            )
        )

    env_path = out_root / "env_metadata.json"
    with env_path.open("w", encoding="utf-8") as handle:
        json.dump(env_meta, handle, indent=2)

    csv_a = _write_csv(out_root / "part_a_tensor_ops.csv", part_a_rows)
    csv_b = _write_csv(out_root / "part_b_imagenette_pipeline.csv", part_b_rows)
    csv_c = _write_csv(out_root / "part_c_op_benchmarks.csv", part_c_rows)
    csv_d = _write_csv(out_root / "part_d_resnet18_benchmarks.csv", part_d_rows)

    fig1_path = out_root / "fig01_layout_conversion_vs_conv2d.png"
    fig2_path = out_root / "fig02_operator_layout_comparison.png"
    fig3_path = out_root / "fig03_resnet18_layout_gpu_vs_e2e.png"
    plot_conversion_vs_conv2d(part_c_rows, fig1_path)
    plot_operator_layout_comparison(part_c_rows, fig2_path)
    plot_resnet18_gpu_vs_e2e(part_d_rows, fig3_path)

    return {
        "output_dir": out_root,
        "env_metadata": env_meta,
        "part_a_rows": part_a_rows,
        "part_b_rows": part_b_rows,
        "part_c_rows": part_c_rows,
        "part_d_rows": part_d_rows,
        "artifacts": {
            "env_metadata": env_path,
            "part_a_csv": csv_a,
            "part_b_csv": csv_b,
            "part_c_csv": csv_c,
            "part_d_csv": csv_d,
            "fig01": fig1_path,
            "fig02": fig2_path,
            "fig03": fig3_path,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Experiment 01-01: Tensor Layout & Copy Analysis (Stride, Storage, Channels Last)."
    )
    parser.add_argument("--device", default="auto", help="Target compute device: auto, cuda, or cpu.")
    parser.add_argument("--include-cpu", action="store_true", help="Also collect CPU FP32 measurements.")
    parser.add_argument("--batch-size", type=int, default=32, help="Primary batch size for GPU benchmarks.")
    parser.add_argument("--gpu-warmup", type=int, default=20)
    parser.add_argument("--gpu-iters", type=int, default=100)
    parser.add_argument("--cpu-warmup", type=int, default=5)
    parser.add_argument("--cpu-iters", type=int, default=30)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=None, help="Override artifact output directory.")
    parser.add_argument("--no-pretrained", action="store_true", help="Skip pretrained weights for offline smoke runs.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    _ensure_env()

    result = run_experiment_01_01(
        device=args.device,
        include_cpu=args.include_cpu,
        batch_size=args.batch_size,
        gpu_warmup=args.gpu_warmup,
        gpu_iters=args.gpu_iters,
        cpu_warmup=args.cpu_warmup,
        cpu_iters=args.cpu_iters,
        output_dir=args.output_dir,
        pretrained=not args.no_pretrained,
        seed=args.seed,
    )
    meta = result["env_metadata"]
    print("=== Experiment 01-01: Tensor Layout & Copy Analysis ===")
    print(f"Device      : {meta['device_resolved']} | GPU: {meta['gpu_name']} ({meta['gpu_vram_mib']} MiB)")
    print(f"PyTorch     : {meta['torch_version']} | CUDA: {meta['cuda_runtime_version']} | cuDNN: {meta['cudnn_version']}")
    print(f"TF32        : matmul={meta['tf32_matmul_enabled']} cudnn={meta['tf32_cudnn_enabled']}")
    print(f"Output Dir  : {result['output_dir']}")
    print(
        f"Rows Saved  : PartA={len(result['part_a_rows'])}, PartB={len(result['part_b_rows'])}, "
        f"PartC={len(result['part_c_rows'])}, PartD={len(result['part_d_rows'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
