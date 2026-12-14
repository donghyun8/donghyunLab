"""Unified CLI launcher for TensorBoard, Netron, JupyterLab, and Perfetto trace inspection."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for candidate in (str(REPO_ROOT), str(SRC_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)

from cvwb.config import WorkbenchConfig, load_config
from cvwb.env import already_imported_ml_libs, bootstrap
from cvwb.viz.toolchain import (
    build_tensorboard_command,
    format_perfetto_instructions,
    launch_netron,
)

_BOOTSTRAPPED = False


def _ensure_env(profile: str | None = None) -> WorkbenchConfig:
    global _BOOTSTRAPPED
    if not _BOOTSTRAPPED and not already_imported_ml_libs():
        cfg = bootstrap(profile=profile, create_dirs=True)
        _BOOTSTRAPPED = True
        return cfg
    _BOOTSTRAPPED = True
    return load_config(profile=profile, apply_env=True, create_dirs=True)


def build_jupyter_command(
    notebook_dir: Path | str,
    port: int = 8888,
    no_browser: bool = False,
    kernel_name: str = "donghyunlab",
) -> list[str]:
    """Build the argv list to start JupyterLab anchored at notebook_dir."""
    cmd = [
        sys.executable,
        "-m",
        "jupyterlab",
        f"--notebook-dir={Path(notebook_dir).expanduser().resolve()}",
        f"--ServerApp.port={int(port)}",
        f"--MultiKernelManager.default_kernel_name={kernel_name}",
    ]
    if no_browser:
        cmd.append("--no-browser")
    return cmd


def _cmd_tensorboard(args: argparse.Namespace) -> int:
    cfg = _ensure_env(profile=args.profile)
    logdir = Path(args.logdir).expanduser().resolve() if args.logdir else (cfg.paths.runs_root / "tensorboard")
    cmd = build_tensorboard_command(logdir=logdir, host=args.host, port=args.port, runs_root=cfg.paths.runs_root)
    print(f"[TensorBoard] logdir={logdir}")
    print(f"[TensorBoard] url=http://{args.host}:{args.port}")
    if args.dry_run:
        print("Command:", " ".join(cmd))
        return 0
    return subprocess.call(cmd)


def _cmd_netron(args: argparse.Namespace) -> int:
    _ensure_env(profile=args.profile)
    model_path = Path(args.model).expanduser().resolve()
    if not model_path.is_file():
        print(f"[Netron] Model file not found: {model_path}", file=sys.stderr)
        return 1
    print(f"[Netron] model={model_path}")
    print(f"[Netron] url=http://{args.host}:{args.port}")
    if args.dry_run:
        print(
            f"Dry-run: netron.start({str(model_path)!r}, "
            f"address=({args.host!r}, {args.port}), browse={not args.no_browser}, wait=True)"
        )
        return 0
    launch_netron(
        model_path=model_path,
        host=args.host,
        port=args.port,
        browse=not args.no_browser,
        wait=True,
    )
    return 0


def _cmd_jupyter(args: argparse.Namespace) -> int:
    cfg = _ensure_env(profile=args.profile)
    notebook_dir = Path(args.notebook_dir).expanduser().resolve() if args.notebook_dir else cfg.repo_root
    cmd = build_jupyter_command(
        notebook_dir=notebook_dir,
        port=args.port,
        no_browser=args.no_browser,
        kernel_name=args.kernel,
    )
    print(f"[JupyterLab] root={notebook_dir} kernel={args.kernel}")
    if args.dry_run:
        print("Command:", " ".join(cmd))
        return 0
    return subprocess.call(cmd)


def _cmd_perfetto(args: argparse.Namespace) -> int:
    cfg = _ensure_env(profile=args.profile)
    profiler_root = (cfg.paths.runs_root / "profiler").resolve()
    profiler_root.mkdir(parents=True, exist_ok=True)

    if args.trace:
        trace_path = Path(args.trace).expanduser().resolve()
        print(format_perfetto_instructions(trace_path))
        return 0

    traces = sorted(profiler_root.rglob("*.pt.trace.json"))
    if traces:
        print(f"Found {len(traces)} trace file(s) under {profiler_root}:")
        for trace in traces:
            print(f"  - {trace}")
        print("")
        print(format_perfetto_instructions(traces[-1]))
    else:
        print(f"No .pt.trace.json files found under {profiler_root}.")
        print(format_perfetto_instructions(profiler_root / "<run_name>.pt.trace.json"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Launch donghyunLab visualization and profiling tools.")
    parser.add_argument("--profile", default=None, help="Hardware profile override.")
    subparsers = parser.add_subparsers(dest="tool", required=True)

    tb = subparsers.add_parser("tensorboard", help="Launch TensorBoard on <runs_root>/tensorboard.")
    tb.add_argument("--logdir", default=None, help="Override TensorBoard log directory.")
    tb.add_argument("--host", default="127.0.0.1")
    tb.add_argument("--port", type=int, default=6006)
    tb.add_argument("--dry-run", action="store_true", help="Print command without launching.")
    tb.set_defaults(func=_cmd_tensorboard)

    nt = subparsers.add_parser("netron", help="Launch Netron on an ONNX or PyTorch model file.")
    nt.add_argument("--model", required=True, help="Path to .onnx or model graph file.")
    nt.add_argument("--host", default="127.0.0.1")
    nt.add_argument("--port", type=int, default=8080)
    nt.add_argument("--no-browser", action="store_true", help="Do not automatically open web browser.")
    nt.add_argument("--dry-run", action="store_true", help="Validate path and print launch configuration.")
    nt.set_defaults(func=_cmd_netron)

    jp = subparsers.add_parser("jupyter", help="Launch JupyterLab configured with the donghyunlab kernel.")
    jp.add_argument("--notebook-dir", default=None, help="Root directory for JupyterLab (defaults to repo root).")
    jp.add_argument("--port", type=int, default=8888)
    jp.add_argument("--kernel", default="donghyunlab", help="Default IPython kernel name.")
    jp.add_argument("--no-browser", action="store_true")
    jp.add_argument("--dry-run", action="store_true", help="Print command without launching.")
    jp.set_defaults(func=_cmd_jupyter)

    pf = subparsers.add_parser("perfetto", help="List PyTorch Profiler traces and print Perfetto UI instructions.")
    pf.add_argument("--trace", default=None, help="Optional specific .pt.trace.json file path.")
    pf.set_defaults(func=_cmd_perfetto)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
