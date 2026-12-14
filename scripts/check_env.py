"""Verify Python, CUDA, relative path resolution, cache env vars, and core packages."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

REPO_ROOT_HINT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT_HINT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from cvwb.config import list_profiles, load_profile
from cvwb.env import already_imported_ml_libs, bootstrap

REQUIRED_IMPORTS: tuple[tuple[str, str], ...] = (
    ("torch", "torch"),
    ("torchvision", "torchvision"),
    ("timm", "timm"),
    ("ultralytics", "ultralytics"),
    ("transformers", "transformers"),
    ("albumentations", "albumentations"),
    ("tensorboard", "tensorboard"),
    ("netron", "netron"),
    ("jupyterlab", "jupyterlab"),
    ("open3d", "open3d"),
    ("pytest", "pytest"),
    ("yaml", "PyYAML"),
    ("requests", "requests"),
    ("tqdm", "tqdm"),
    ("sklearn", "scikit-learn"),
    ("matplotlib", "matplotlib"),
    ("seaborn", "seaborn"),
    ("onnx", "onnx"),
    ("numpy", "numpy"),
    ("cv2", "opencv-python"),
    ("PIL", "pillow"),
    ("ipykernel", "ipykernel"),
)


def _pkg_version(import_name: str, dist_name: str) -> str:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        module = sys.modules.get(import_name)
        return str(getattr(module, "__version__", "unknown"))


def _check_fiftyone(import_module: bool) -> dict[str, Any]:
    spec = importlib.util.find_spec("fiftyone")
    if spec is None:
        return {"ok": False, "version": None, "mode": "missing", "error": "fiftyone not installed"}
    try:
        version = importlib.metadata.version("fiftyone")
    except importlib.metadata.PackageNotFoundError:
        version = "unknown"

    result: dict[str, Any] = {
        "ok": True,
        "version": version,
        "mode": "metadata_lazy",
        "database_dir_env": os.environ.get("FIFTYONE_DATABASE_DIR"),
        "dataset_zoo_dir_env": os.environ.get("FIFTYONE_DATASET_ZOO_DIR"),
    }
    if import_module:
        try:
            fo_config = importlib.import_module("fiftyone.core.config")
            cfg = fo_config.load_config()
            result["mode"] = "config_import"
            result["configured_database_dir"] = str(cfg.database_dir)
            result["configured_dataset_zoo_dir"] = str(cfg.dataset_zoo_dir)
        except Exception as exc:  # noqa: BLE001
            result["ok"] = False
            result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _check_cuda() -> dict[str, Any]:
    import torch

    info: dict[str, Any] = {
        "torch_version": torch.__version__,
        "cuda_compiled": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cudnn_version": torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "devices": [],
        "smoke_test_ok": False,
    }
    if not torch.cuda.is_available():
        return info

    for idx in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(idx)
        info["devices"].append(
            {
                "index": idx,
                "name": props.name,
                "total_vram_mib": round(props.total_memory / (1024 * 1024)),
                "compute_capability": f"{props.major}.{props.minor}",
            }
        )

    x = torch.randn((256, 256), device="cuda", dtype=torch.float16)
    y = torch.matmul(x, x.T)
    torch.cuda.synchronize()
    info["smoke_test_ok"] = bool(torch.isfinite(y).all().item())
    info["bf16_supported"] = bool(torch.cuda.is_bf16_supported())
    del x, y
    torch.cuda.empty_cache()
    return info


def run_checks(require_cuda: bool = False, import_fiftyone: bool = False) -> tuple[bool, dict[str, Any]]:
    pre_imported = already_imported_ml_libs()
    cfg = bootstrap(create_dirs=True)

    profiles_loaded: dict[str, str] = {}
    for prof_name in list_profiles(cfg.repo_root):
        loaded = load_profile(prof_name, repo_root=cfg.repo_root)
        profiles_loaded[prof_name] = loaded.device

    packages: dict[str, dict[str, Any]] = {}
    failures: list[str] = []

    for mod_name, dist_name in REQUIRED_IMPORTS:
        try:
            importlib.import_module(mod_name)
            packages[mod_name] = {"ok": True, "version": _pkg_version(mod_name, dist_name)}
        except Exception as exc:  # noqa: BLE001
            packages[mod_name] = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            failures.append(f"import {mod_name}: {exc}")

    fiftyone_info = _check_fiftyone(import_module=import_fiftyone)
    if not fiftyone_info["ok"]:
        failures.append(f"fiftyone: {fiftyone_info.get('error')}")

    cuda_info = _check_cuda() if packages["torch"]["ok"] else {"cuda_available": False}
    if require_cuda and not cuda_info.get("cuda_available"):
        failures.append("CUDA requested via --require-cuda but torch.cuda.is_available() is False")
    if cuda_info.get("cuda_available") and not cuda_info.get("smoke_test_ok"):
        failures.append("CUDA FP16 matmul smoke test failed")

    report: dict[str, Any] = {
        "ok": len(failures) == 0,
        "python": {
            "version": platform.python_version(),
            "executable": sys.executable,
            "platform": platform.platform(),
        },
        "bootstrap": {
            "pre_imported_ml_libs": pre_imported,
            "repo_root": str(cfg.repo_root),
            "active_profile": cfg.profile.name,
            "available_profiles": profiles_loaded,
        },
        "paths": {
            "data_root": str(cfg.paths.data_root),
            "model_root": str(cfg.paths.model_root),
            "runs_root": str(cfg.paths.runs_root),
            "cache_root": str(cfg.paths.cache_root),
        },
        "cache_env": {k: os.environ.get(k) for k in cfg.paths.cache_env_vars()},
        "cuda": cuda_info,
        "packages": packages,
        "fiftyone": fiftyone_info,
        "failures": failures,
    }
    return report["ok"], report


def _print_human_report(report: dict[str, Any]) -> None:
    print("=== CV Workbench Environment Check ===")
    print(f"Python       : {report['python']['version']} ({report['python']['executable']})")
    print(f"Repo Root    : {report['bootstrap']['repo_root']}")
    print(f"Profile      : {report['bootstrap']['active_profile']} (available: {', '.join(report['bootstrap']['available_profiles'])})")
    print(f"Pre-imports  : {report['bootstrap']['pre_imported_ml_libs']}")
    print("")
    print("Resolved Paths:")
    for key, val in report["paths"].items():
        print(f"  {key:12s}: {val}")
    print("")
    print("Cache Environment Variables:")
    for key, val in report["cache_env"].items():
        print(f"  {key:26s}: {val}")
    print("")
    cuda = report["cuda"]
    print("PyTorch & CUDA:")
    print(f"  torch        : {cuda.get('torch_version')} (CUDA build: {cuda.get('cuda_compiled')})")
    print(f"  cuda_avail   : {cuda.get('cuda_available')} | cuDNN: {cuda.get('cudnn_version')} | bf16: {cuda.get('bf16_supported')}")
    for dev in cuda.get("devices", []):
        print(
            f"  GPU {dev['index']}        : {dev['name']} "
            f"({dev['total_vram_mib']} MiB, SM {dev['compute_capability']})"
        )
    if cuda.get("cuda_available"):
        print(f"  smoke_test   : {'PASS' if cuda.get('smoke_test_ok') else 'FAIL'}")
    print("")
    print("Core Packages:")
    for name, status in report["packages"].items():
        if status["ok"]:
            print(f"  [OK]   {name:16s} {status['version']}")
        else:
            print(f"  [FAIL] {name:16s} {status['error']}")
    fo = report["fiftyone"]
    fo_tag = "[OK]  " if fo["ok"] else "[FAIL]"
    print(f"  {fo_tag} {'fiftyone':16s} {fo.get('version')} ({fo.get('mode')})")
    if report["failures"]:
        print("")
        print("Failures:")
        for item in report["failures"]:
            print(f"  - {item}")
    print("")
    print(f"Overall Status: {'PASS' if report['ok'] else 'FAIL'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify donghyunLab environment and CUDA setup.")
    parser.add_argument("--json", action="store_true", help="Emit report as JSON.")
    parser.add_argument("--require-cuda", action="store_true", help="Fail if CUDA is not available.")
    parser.add_argument(
        "--import-fiftyone",
        action="store_true",
        help="Import fiftyone.core.config to verify cache path binding.",
    )
    args = parser.parse_args(argv)

    ok, report = run_checks(
        require_cuda=args.require_cuda,
        import_fiftyone=args.import_fiftyone,
    )
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_human_report(report)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
