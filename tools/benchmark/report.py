"""Benchmark report serialization (JSON/CSV) under `<runs_root>/benchmarks/` and summary plots."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from cvwb.config import load_config
from cvwb.env import already_imported_ml_libs, bootstrap
from tools.benchmark.runner import BenchmarkRecord

CSV_COLUMNS: tuple[str, ...] = (
    "model_name",
    "task",
    "library",
    "device",
    "requested_precision",
    "effective_precision",
    "status",
    "batch_size",
    "latency_mean_ms",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "latency_min_ms",
    "latency_max_ms",
    "e2e_mean_ms",
    "e2e_p50_ms",
    "e2e_p95_ms",
    "e2e_p99_ms",
    "memory_format",
    "fps",
    "peak_vram_mb",
    "param_count_m",
    "hardware_name",
    "error_message",
    "timestamp_utc",
)


def _normalize_record(rec: BenchmarkRecord | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(rec, BenchmarkRecord):
        return rec.to_dict()
    return dict(rec)


def _resolve_benchmark_dir(runs_root: Path | str | None = None) -> Path:
    if runs_root is not None:
        root = Path(runs_root).expanduser().resolve()
    else:
        cfg = (
            load_config(apply_env=True, create_dirs=True)
            if already_imported_ml_libs()
            else bootstrap(create_dirs=True)
        )
        root = cfg.paths.runs_root
    out_dir = (root / "benchmarks").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def save_benchmark_report(
    records: Sequence[BenchmarkRecord | Mapping[str, Any]],
    run_name: str = "benchmark",
    runs_root: Path | str | None = None,
) -> dict[str, Path]:
    """Write structured JSON and CSV benchmark reports into `<runs_root>/benchmarks/`."""
    out_dir = _resolve_benchmark_dir(runs_root)
    rows = [_normalize_record(r) for r in records]

    json_path = out_dir / f"{run_name}.json"
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "run_name": run_name,
                "num_records": len(rows),
                "records": rows,
            },
            handle,
            indent=2,
        )

    metric_keys = sorted(
        {
            str(k)
            for row in rows
            if isinstance(row.get("metrics"), Mapping)
            for k in row["metrics"].keys()
        }
    )
    fieldnames = list(CSV_COLUMNS) + [f"metric_{k}" for k in metric_keys]

    csv_path = out_dir / f"{run_name}.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat: dict[str, Any] = {col: row.get(col) for col in CSV_COLUMNS}
            metrics = row.get("metrics") or {}
            for k in metric_keys:
                flat[f"metric_{k}"] = metrics.get(k)
            writer.writerow(flat)

    return {"json": json_path, "csv": csv_path}


def load_benchmark_report(json_path: Path | str) -> list[dict[str, Any]]:
    """Load saved benchmark records from a JSON report file."""
    target = Path(json_path).expanduser().resolve()
    with target.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if isinstance(payload, Mapping) and "records" in payload:
        return list(payload["records"])
    if isinstance(payload, list):
        return payload
    raise ValueError(f"Unrecognized benchmark report format in {target}")


def plot_benchmark_summary(
    records: Sequence[BenchmarkRecord | Mapping[str, Any]],
    title: str = "Model Benchmark Comparison (FP32 vs FP16)",
    save_path: Path | str | None = None,
) -> Any:
    """Render Agg-safe Latency, FPS, and Peak VRAM comparison plots with explicit failure annotations."""
    import matplotlib

    matplotlib.use("Agg", force=False)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    rows = [_normalize_record(r) for r in records]
    if not rows:
        raise ValueError("Cannot plot benchmark summary from an empty record sequence.")

    batch_sizes_by_model: dict[str, set[int]] = {}
    for r in rows:
        batch_sizes_by_model.setdefault(str(r["model_name"]), set()).add(int(r.get("batch_size", 1)))

    def _entry_label(rec: Mapping[str, Any]) -> str:
        name = str(rec["model_name"])
        bs = int(rec.get("batch_size", 1))
        if len(batch_sizes_by_model.get(name, set())) > 1:
            return f"{name} (bs={bs})"
        return name

    models = list(dict.fromkeys(_entry_label(r) for r in rows))
    precisions = list(dict.fromkeys(str(r["requested_precision"]) for r in rows))
    lookup: dict[tuple[str, str], dict[str, Any]] = {
        (_entry_label(r), str(r["requested_precision"])): r for r in rows
    }

    palette = {"fp32": "#2563eb", "fp16": "#10b981", "bf16": "#8b5cf6"}
    x = np.arange(len(models))
    width = 0.72 / max(len(precisions), 1)

    fig = Figure(figsize=(max(12.0, len(models) * 2.4), 4.6), dpi=120)
    FigureCanvasAgg(fig)

    panels = [
        ("latency_mean_ms", "Latency (ms, lower is better)", True),
        ("fps", "Throughput (FPS, higher is better)", False),
        ("peak_vram_mb", "Peak VRAM (MB)", False),
    ]

    for panel_idx, (field_key, ylabel, show_p95) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 3, panel_idx)
        for p_idx, prec in enumerate(precisions):
            offset = (p_idx - (len(precisions) - 1) / 2.0) * width
            vals: list[float] = []
            p95_err: list[float] = []
            statuses: list[str] = []

            for mname in models:
                rec = lookup.get((mname, prec))
                if rec is None or rec.get("status") != "ok" or rec.get(field_key) is None:
                    vals.append(0.0)
                    p95_err.append(0.0)
                    statuses.append(str(rec.get("status", "missing")) if rec else "missing")
                else:
                    mean_v = float(rec[field_key])
                    vals.append(mean_v)
                    if show_p95 and rec.get("latency_p95_ms") is not None:
                        p95_err.append(max(0.0, float(rec["latency_p95_ms"]) - mean_v))
                    else:
                        p95_err.append(0.0)
                    statuses.append("ok")

            color = palette.get(prec, "#64748b")
            bars = ax.bar(
                x + offset,
                vals,
                width=width * 0.92,
                label=prec.upper(),
                color=color,
                alpha=0.88,
            )
            if show_p95 and any(e > 0.0 for e in p95_err):
                ax.errorbar(
                    x + offset,
                    vals,
                    yerr=[np.zeros_like(p95_err), p95_err],
                    fmt="none",
                    ecolor="#1e293b",
                    capsize=2.5,
                    linewidth=1.0,
                )

            for bar, st in zip(bars, statuses):
                if st in ("fp16_failed", "error"):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        0.02,
                        "FAIL",
                        ha="center",
                        va="bottom",
                        fontsize=7,
                        fontweight="bold",
                        color="#dc2626",
                        rotation=90,
                    )

        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=28, ha="right", fontsize=8)
        ax.grid(True, axis="y", linestyle="--", alpha=0.3)
        if panel_idx == 1:
            ax.legend(fontsize=8)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
    return fig
