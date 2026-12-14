"""Visualization and profiling toolchain wrappers anchored to repo runs_root."""

from __future__ import annotations

import inspect
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from cvwb.config import WorkbenchConfig, load_config
from cvwb.env import already_imported_ml_libs, bootstrap

MAX_SAFE_PROFILER_ACTIVE_STEPS = 10
_BOOTSTRAPPED = False


def _ensure_env(profile: str | None = None) -> WorkbenchConfig:
    global _BOOTSTRAPPED
    if not _BOOTSTRAPPED and not already_imported_ml_libs():
        cfg = bootstrap(profile=profile, create_dirs=True)
        _BOOTSTRAPPED = True
        return cfg
    _BOOTSTRAPPED = True
    return load_config(profile=profile, apply_env=True, create_dirs=True)


@dataclass(frozen=True)
class ProfileResult:
    """Summary of a bounded PyTorch Profiler run exported for Perfetto."""

    trace_path: Path
    total_steps: int
    wait: int
    warmup: int
    active: int
    device: str
    summary_table: str
    perfetto_instructions: str


def _resolve_runs_root(runs_root: Path | str | None = None) -> Path:
    if runs_root is not None:
        resolved = Path(runs_root).expanduser().resolve()
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved
    cfg = _ensure_env()
    return cfg.paths.runs_root


def get_tensorboard_logdir(
    experiment_name: str,
    run_name: str | None = None,
    runs_root: Path | str | None = None,
) -> Path:
    """Resolve and create `<runs_root>/tensorboard/<experiment>/<run>`."""
    root = _resolve_runs_root(runs_root)
    stamp = run_name or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    logdir = (root / "tensorboard" / experiment_name / stamp).resolve()
    logdir.mkdir(parents=True, exist_ok=True)
    return logdir


def create_summary_writer(
    experiment_name: str,
    run_name: str | None = None,
    runs_root: Path | str | None = None,
    **writer_kwargs: Any,
) -> Any:
    """Create a TensorBoard SummaryWriter writing under `<runs_root>/tensorboard`."""
    _ensure_env()
    logdir = get_tensorboard_logdir(experiment_name, run_name=run_name, runs_root=runs_root)
    from torch.utils.tensorboard import SummaryWriter

    return SummaryWriter(log_dir=str(logdir), **writer_kwargs)


def log_scalars_dict(
    writer: Any,
    scalars: Mapping[str, float],
    step: int,
    prefix: str = "",
) -> None:
    """Write a mapping of scalar metrics to a SummaryWriter at a given global step."""
    clean_prefix = prefix.strip("/")
    for key, value in scalars.items():
        tag = f"{clean_prefix}/{key}" if clean_prefix else str(key)
        writer.add_scalar(tag, float(value), global_step=int(step))


def build_tensorboard_command(
    logdir: Path | str | None = None,
    host: str = "127.0.0.1",
    port: int = 6006,
    runs_root: Path | str | None = None,
) -> list[str]:
    """Return the argv list to launch TensorBoard via the current Python interpreter."""
    target = Path(logdir).expanduser().resolve() if logdir else (_resolve_runs_root(runs_root) / "tensorboard")
    target.mkdir(parents=True, exist_ok=True)
    return [
        sys.executable,
        "-m",
        "tensorboard.main",
        "run_main",
        "--logdir",
        str(target),
        "--host",
        host,
        "--port",
        str(port),
    ]


def export_onnx_for_netron(
    model: Any,
    sample_input: Any,
    output_path: Path | str | None = None,
    model_name: str = "model",
    opset_version: int = 17,
    input_names: Sequence[str] | None = None,
    output_names: Sequence[str] | None = None,
    dynamic_axes: Mapping[str, Mapping[int, str]] | None = None,
    runs_root: Path | str | None = None,
) -> Path:
    """Export a PyTorch module to ONNX under `<runs_root>/netron` for Netron inspection."""
    _ensure_env()
    import torch

    if output_path is not None:
        target = Path(output_path).expanduser().resolve()
    else:
        target = (_resolve_runs_root(runs_root) / "netron" / f"{model_name}.onnx").resolve()
    target.parent.mkdir(parents=True, exist_ok=True)

    was_training = bool(getattr(model, "training", False))
    model.eval()

    export_kwargs: dict[str, Any] = {
        "opset_version": int(opset_version),
        "input_names": list(input_names) if input_names is not None else ["input"],
        "output_names": list(output_names) if output_names is not None else ["output"],
        "do_constant_folding": True,
    }
    if dynamic_axes is not None:
        export_kwargs["dynamic_axes"] = {k: dict(v) for k, v in dynamic_axes.items()}

    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False

    try:
        with torch.no_grad():
            torch.onnx.export(model, sample_input, str(target), **export_kwargs)
    finally:
        model.train(was_training)

    return target


def launch_netron(
    model_path: Path | str,
    host: str = "127.0.0.1",
    port: int = 8080,
    browse: bool = True,
    wait: bool = False,
) -> tuple[str, int]:
    """Start Netron server on a local model graph file (.onnx, .pt, etc.)."""
    _ensure_env()
    target = Path(model_path).expanduser().resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Model file for Netron not found: {target}")

    import netron

    address = netron.start(str(target), address=(host, int(port)), browse=browse)
    if wait:
        try:
            netron.wait()
        except KeyboardInterrupt:
            netron.stop(address)
    return address


def format_perfetto_instructions(trace_path: Path | str) -> str:
    """Format instructions for inspecting an exported PyTorch trace in Perfetto UI."""
    resolved = Path(trace_path).expanduser().resolve()
    return (
        "Perfetto Trace Inspection:\n"
        "  1. Open https://ui.perfetto.dev in a Chromium-based browser.\n"
        "  2. Click 'Open trace file' and select:\n"
        f"     {resolved}\n"
        "  3. Use WASD keys to zoom/pan across CPU ops, CUDA kernels, and memory events."
    )


def profile_model(
    model: Any,
    sample_input: Any,
    trace_dir: Path | str | None = None,
    run_name: str = "profile",
    wait: int = 1,
    warmup: int = 1,
    active: int = 3,
    repeat: int = 1,
    record_shapes: bool = True,
    profile_memory: bool = True,
    with_stack: bool = False,
    runs_root: Path | str | None = None,
) -> ProfileResult:
    """Profile a PyTorch model with a bounded schedule and export a Perfetto JSON trace."""
    if wait < 0 or warmup < 0 or active < 1 or repeat < 1:
        raise ValueError("Profiler schedule requires wait>=0, warmup>=0, active>=1, repeat>=1.")
    if active > MAX_SAFE_PROFILER_ACTIVE_STEPS:
        raise ValueError(
            f"Profiler active={active} exceeds MAX_SAFE_PROFILER_ACTIVE_STEPS="
            f"{MAX_SAFE_PROFILER_ACTIVE_STEPS} to prevent oversized trace files."
        )

    _ensure_env()
    import torch
    from torch.profiler import ProfilerActivity, profile, schedule

    if trace_dir is not None:
        out_dir = Path(trace_dir).expanduser().resolve()
    else:
        out_dir = (_resolve_runs_root(runs_root) / "profiler" / run_name).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = (out_dir / f"{run_name}.pt.trace.json").resolve()

    input_device = str(getattr(sample_input, "device", "cpu"))
    use_cuda = input_device.startswith("cuda") and torch.cuda.is_available()
    activities = [ProfilerActivity.CPU]
    if use_cuda:
        activities.append(ProfilerActivity.CUDA)

    total_steps = (wait + warmup + active) * repeat
    summary_holder: dict[str, str] = {"table": ""}

    def _on_trace_ready(prof: Any) -> None:
        prof.export_chrome_trace(str(trace_path))
        sort_key = "cuda_time_total" if use_cuda else "cpu_time_total"
        summary_holder["table"] = prof.key_averages().table(sort_by=sort_key, row_limit=15)

    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        with torch.no_grad():
            with profile(
                activities=activities,
                schedule=schedule(wait=wait, warmup=warmup, active=active, repeat=repeat),
                on_trace_ready=_on_trace_ready,
                record_shapes=record_shapes,
                profile_memory=profile_memory,
                with_stack=with_stack,
            ) as prof:
                for _ in range(total_steps):
                    if isinstance(sample_input, tuple):
                        _ = model(*sample_input)
                    elif isinstance(sample_input, dict):
                        _ = model(**sample_input)
                    else:
                        _ = model(sample_input)
                    if use_cuda:
                        torch.cuda.synchronize()
                    prof.step()
    finally:
        model.train(was_training)

    return ProfileResult(
        trace_path=trace_path,
        total_steps=total_steps,
        wait=wait,
        warmup=warmup,
        active=active,
        device=input_device,
        summary_table=summary_holder["table"],
        perfetto_instructions=format_perfetto_instructions(trace_path),
    )


def load_point_cloud(path: Path | str) -> Any:
    """Load a 3D point cloud (.ply, .pcd, .xyz, .pts) using Open3D."""
    _ensure_env()
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Point cloud file not found: {target}")

    import open3d as o3d

    pcd = o3d.io.read_point_cloud(str(target))
    if pcd.is_empty():
        raise ValueError(f"Loaded point cloud is empty: {target}")
    return pcd


def load_triangle_mesh(path: Path | str, compute_normals: bool = True) -> Any:
    """Load a 3D triangle mesh (.ply, .obj, .stl) using Open3D."""
    _ensure_env()
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        raise FileNotFoundError(f"Triangle mesh file not found: {target}")

    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(target))
    if mesh.is_empty():
        raise ValueError(f"Loaded triangle mesh is empty: {target}")
    if compute_normals and not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    return mesh


def open3d_smoke_check(mesh_or_pcd_path: Path | str | None = None) -> dict[str, Any]:
    """Run a headless Open3D geometry and point-cloud processing smoke verification."""
    _ensure_env()
    import numpy as np
    import open3d as o3d

    if mesh_or_pcd_path is not None:
        target = Path(mesh_or_pcd_path).expanduser().resolve()
        if not target.is_file():
            raise FileNotFoundError(f"Geometry file not found: {target}")
        mesh = o3d.io.read_triangle_mesh(str(target))
        if not mesh.is_empty() and len(mesh.triangles) > 0:
            mesh.compute_vertex_normals()
            pcd = mesh.sample_points_uniformly(number_of_points=1024)
            num_vertices = len(mesh.vertices)
            num_triangles = len(mesh.triangles)
            source = str(target)
        else:
            pcd = o3d.io.read_point_cloud(str(target))
            if pcd.is_empty():
                raise ValueError(f"Open3D could not read non-empty geometry from {target}")
            num_vertices = 0
            num_triangles = 0
            source = str(target)
    else:
        mesh = o3d.geometry.TriangleMesh.create_sphere(radius=1.0, resolution=12)
        mesh.compute_vertex_normals()
        pcd = mesh.sample_points_uniformly(number_of_points=512)
        num_vertices = len(mesh.vertices)
        num_triangles = len(mesh.triangles)
        source = "synthetic_sphere"

    bbox = pcd.get_axis_aligned_bounding_box()
    extent = np.asarray(bbox.get_extent(), dtype=float)
    voxel_size = float(max(extent.max() / 12.0, 1e-3))
    down = pcd.voxel_down_sample(voxel_size=voxel_size)
    down.estimate_normals()

    return {
        "ok": len(pcd.points) > 0 and len(down.points) > 0,
        "open3d_version": str(o3d.__version__),
        "source": source,
        "num_vertices": int(num_vertices),
        "num_triangles": int(num_triangles),
        "num_points": int(len(pcd.points)),
        "voxel_downsampled_points": int(len(down.points)),
        "aabb_min": [round(float(v), 5) for v in bbox.get_min_bound()],
        "aabb_max": [round(float(v), 5) for v in bbox.get_max_bound()],
    }


def render_point_cloud_projections(
    points_xyz: Any,
    colors_rgb: Any | None = None,
    title: str = "Point Cloud Orthographic Projections",
    point_size: float = 4.0,
    save_path: Path | str | None = None,
) -> Any:
    """Render Agg-safe XY, XZ, and YZ orthographic scatter views of a 3D point cloud."""
    import matplotlib
    import numpy as np

    matplotlib.use("Agg", force=False)
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    pts = np.asarray(points_xyz, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points_xyz with shape (N, 3), got {pts.shape}")

    c_arg: Any = pts[:, 2]
    if colors_rgb is not None:
        arr = np.asarray(colors_rgb, dtype=np.float32)
        if arr.max() > 1.0:
            arr = arr / 255.0
        c_arg = np.clip(arr, 0.0, 1.0)

    fig = Figure(figsize=(12, 4), dpi=120)
    FigureCanvasAgg(fig)
    views = [
        (0, 1, "XY (Top)", "X", "Y"),
        (0, 2, "XZ (Front)", "X", "Z"),
        (1, 2, "YZ (Side)", "Y", "Z"),
    ]
    for idx, (xi, yi, subtitle, xlabel, ylabel) in enumerate(views, start=1):
        ax = fig.add_subplot(1, 3, idx)
        ax.scatter(pts[:, xi], pts[:, yi], c=c_arg, s=point_size, alpha=0.8, linewidths=0)
        ax.set_title(subtitle)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, linestyle="--", alpha=0.3)

    fig.suptitle(title)
    fig.tight_layout()

    if save_path is not None:
        out = Path(save_path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")

    return fig
