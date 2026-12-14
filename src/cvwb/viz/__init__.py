"""Visualization toolchain helpers (TensorBoard, Netron, PyTorch Profiler, Open3D)."""

from cvwb.viz.toolchain import (
    ProfileResult,
    build_tensorboard_command,
    create_summary_writer,
    export_onnx_for_netron,
    format_perfetto_instructions,
    get_tensorboard_logdir,
    launch_netron,
    load_point_cloud,
    load_triangle_mesh,
    log_scalars_dict,
    open3d_smoke_check,
    profile_model,
    render_point_cloud_projections,
)

__all__ = [
    "ProfileResult",
    "build_tensorboard_command",
    "create_summary_writer",
    "export_onnx_for_netron",
    "format_perfetto_instructions",
    "get_tensorboard_logdir",
    "launch_netron",
    "load_point_cloud",
    "load_triangle_mesh",
    "log_scalars_dict",
    "open3d_smoke_check",
    "profile_model",
    "render_point_cloud_projections",
]
