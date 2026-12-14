"""Unit tests for Experiment 01-01 (Tensor Layout & Copy Analysis)."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for _candidate in (str(REPO_ROOT), str(SRC_DIR)):
    if _candidate not in sys.path:
        sys.path.insert(0, _candidate)

EXP_SCRIPT = REPO_ROOT / "experiments" / "01_tensor_scope" / "exp_01_01_layout_copy.py"


def _load_exp_module() -> Any:
    spec = importlib.util.spec_from_file_location("exp_01_01_layout_copy", EXP_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_strided_offset_formula_across_layouts() -> None:
    from cvwb.env import already_imported_ml_libs, bootstrap

    if not already_imported_ml_libs():
        bootstrap(create_dirs=True)

    import torch

    exp = _load_exp_module()
    base = torch.arange(2 * 3 * 4 * 5, dtype=torch.float32).reshape(2, 3, 4, 5)
    variants = [
        base,
        base.transpose(2, 3),
        base.permute(0, 2, 3, 1),
        base[:, 1:, 1:3, 2:],
        base.to(memory_format=torch.channels_last),
        torch.arange(4, dtype=torch.float32).reshape(1, 4).expand(3, 4),
    ]
    for tensor in variants:
        check = exp.verify_strided_offset_formula(tensor)
        assert check["verified"] is True
        assert check["base_ptr_match"] is True
        assert check["max_abs_error"] == 0.0
        assert check["num_checked"] >= 3

    sliced_info = exp.inspect_tensor_layout(base[:, 1:, 1:3, 2:])
    assert sliced_info["storage_offset"] > 0
    assert exp.shares_storage(base, base[:, 1:, 1:3, 2:]) is True

    ch_last = base.to(memory_format=torch.channels_last)
    ch_info = exp.inspect_tensor_layout(ch_last)
    assert ch_info["shape"] == (2, 3, 4, 5)
    assert ch_info["stride"] == (60, 1, 15, 3)
    assert ch_info["is_contiguous_channels_last"] is True
    assert exp.shares_storage(base, ch_last) is False


def test_analyze_tensor_operations_copy_and_error_contracts() -> None:
    exp = _load_exp_module()
    rows = exp.analyze_tensor_operations()
    by_op = {r["operation"]: r for r in rows}

    assert by_op["view_contiguous"]["shares_storage"] is True
    assert by_op["view_contiguous"]["copy_occurred"] is False

    assert by_op["view_noncontiguous_error"]["error_type"] == "RuntimeError"
    assert by_op["reshape_contiguous"]["shares_storage"] is True
    assert by_op["reshape_noncontiguous"]["shares_storage"] is False
    assert by_op["reshape_noncontiguous"]["copy_occurred"] is True

    assert by_op["contiguous_on_contiguous"]["shares_storage"] is True
    assert by_op["contiguous_on_noncontiguous"]["shares_storage"] is False
    assert by_op["contiguous_on_noncontiguous"]["copy_occurred"] is True

    assert by_op["slice_offset"]["storage_offset"] > 0
    assert by_op["slice_offset"]["shares_storage"] is True

    assert by_op["expand_stride_zero"]["stride"] == "(0, 1)"
    assert by_op["expand_stride_zero"]["shares_storage"] is True
    assert "mutated all rows=True" in by_op["expand_stride_zero"]["note"]

    assert by_op["to_channels_last"]["shape"] == "(2, 3, 4, 5)"
    assert by_op["to_channels_last"]["stride"] == "(60, 1, 15, 3)"
    assert by_op["to_channels_last"]["copy_occurred"] is True


def test_experiment_01_01_cpu_smoke_outputs_and_invariants(tmp_path: Path) -> None:
    exp = _load_exp_module()
    out_dir = tmp_path / "exp_01_01_smoke"
    result = exp.run_experiment_01_01(
        device="cpu",
        include_cpu=False,
        batch_size=2,
        cpu_warmup=1,
        cpu_iters=3,
        output_dir=out_dir,
        pretrained=False,
        allow_synthetic_fallback=True,
        seed=42,
    )

    artifacts = result["artifacts"]
    for key in (
        "env_metadata",
        "part_a_csv",
        "part_b_csv",
        "part_c_csv",
        "part_d_csv",
        "fig01",
        "fig02",
        "fig03",
    ):
        assert artifacts[key].is_file(), f"Missing artifact: {key}"
        assert artifacts[key].stat().st_size > 0

    meta = json.loads(artifacts["env_metadata"].read_text(encoding="utf-8"))
    assert meta["device_resolved"] == "cpu"
    assert meta["torch_version"]

    with artifacts["part_c_csv"].open("r", encoding="utf-8") as handle:
        part_c = list(csv.DictReader(handle))
    assert len(part_c) >= 15
    for row in part_c:
        assert row["allclose_ok"] == "True", f"Numerical mismatch on {row['op_name']} {row['layout_variant']}"
        p50 = float(row["gpu_p50_ms"])
        p95 = float(row["gpu_p95_ms"])
        p99 = float(row["gpu_p99_ms"])
        assert p50 <= p95 + 1e-6 <= p99 + 2e-6

    with artifacts["part_d_csv"].open("r", encoding="utf-8") as handle:
        part_d = list(csv.DictReader(handle))
    assert len(part_d) == 4
    for row in part_d:
        assert float(row["top1_match_rate_vs_nchw_fp32"]) == pytest.approx(1.0)
        assert float(row["e2e_p50_ms"]) <= float(row["e2e_p95_ms"]) + 1e-6 <= float(row["e2e_p99_ms"]) + 2e-6
