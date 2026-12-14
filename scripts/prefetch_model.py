"""Command-line interface for inspecting, prefetching, and verifying pretrained models."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

from cvwb.env import bootstrap
from cvwb.models import (
    ClassificationOutput,
    DetectionOutput,
    ModelRegistry,
    ModelSpec,
    load_model,
    load_model_registry,
)


def _format_input_size(input_size: tuple[int, int] | None) -> str:
    if input_size is None:
        return "variable"
    return f"{input_size[0]}x{input_size[1]}"


def _print_list(registry: ModelRegistry) -> None:
    header = (
        f"{'Name':<28} {'Task':<15} {'Library':<12} {'Input':<10} "
        f"{'VRAM(MB)':>8}  {'FP16':<5} {'Lightweight'}"
    )
    print(header)
    print("-" * len(header))
    for spec in registry.models.values():
        fp16_str = "yes" if spec.fp16_verified else "no"
        light_str = "yes" if spec.lightweight else "no"
        print(
            f"{spec.name:<28} {spec.task:<15} {spec.library:<12} "
            f"{_format_input_size(spec.input_size):<10} "
            f"{spec.estimated_vram_mb:>8}  {fp16_str:<5} {light_str}"
        )


def _print_info(spec: ModelSpec, model_root: Path) -> None:
    print(f"Name:              {spec.name}")
    print(f"Task:              {spec.task}")
    print(f"Library:           {spec.library}")
    print(f"Model ID:          {spec.model_id}")
    print(f"Weights:           {spec.weights}")
    print(f"Input Size:        {_format_input_size(spec.input_size)}")
    print(f"Color Format:      {spec.color_format}")
    print(f"Mean:              {list(spec.mean)}")
    print(f"Std:               {list(spec.std)}")
    print(f"Num Classes:       {spec.num_classes}")
    print(f"Output Schema:     {spec.output_schema}")
    print(f"Estimated VRAM:    {spec.estimated_vram_mb} MB")
    print(f"FP16 Verified:     {'yes' if spec.fp16_verified else 'no'}")
    if spec.fp16_notes:
        print(f"FP16 Notes:        {spec.fp16_notes}")
    print(f"Lightweight:       {'yes' if spec.lightweight else 'no'}")
    print(f"Weight Cache Dir:  {spec.weight_dir(model_root)}")
    if spec.library == "ultralytics":
        print(f"Weight File Path:  {spec.ultralytics_weight_path(model_root)}")
    if spec.description:
        print(f"Description:       {spec.description}")
    print(f"Reference:         {spec.reference}")


def _verify_single_forward(adapter: Any) -> str:
    from PIL import Image

    height, width = adapter.spec.input_size or (256, 256)
    dummy_image = Image.new("RGB", (width, height), color=(128, 128, 128))

    t0 = time.perf_counter()
    output = adapter.predict(dummy_image, score_threshold=0.25, topk=3)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if isinstance(output, ClassificationOutput):
        top1_label = output.topk_labels[0][0]
        top1_score = float(output.topk_scores[0, 0].item())
        return (
            f"logits={tuple(output.logits.shape)}, top1={top1_label!r} ({top1_score:.4f}), "
            f"time={elapsed_ms:.1f} ms"
        )
    if isinstance(output, DetectionOutput):
        return (
            f"detections={len(output.label_names)}, boxes={tuple(output.boxes_xyxy.shape)}, "
            f"time={elapsed_ms:.1f} ms"
        )
    return f"output={type(output).__name__}, time={elapsed_ms:.1f} ms"


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for the model prefetch CLI."""
    parser = argparse.ArgumentParser(
        prog="prefetch_model.py",
        description="Inspect, prefetch, and verify pretrained models from model_zoo/registry.yaml.",
    )
    parser.add_argument(
        "models",
        nargs="*",
        help="One or more registered model names to download and verify.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all registered pretrained models.",
    )
    parser.add_argument(
        "--info",
        metavar="MODEL_NAME",
        help="Show detailed metadata and resolved cache paths for one model.",
    )
    parser.add_argument(
        "--all-lightweight",
        action="store_true",
        help="Prefetch and verify all models marked lightweight=true in model_zoo/registry.yaml.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Target device for verification (cpu, cuda, cuda:0, or auto; default: auto).",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16"),
        default="fp32",
        help="Inference precision for verification (default: fp32).",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=None,
        help="Override configured model_root weight cache directory.",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Load and cache weights without running a synthetic forward pass.",
    )
    parser.add_argument(
        "--no-pretrained",
        action="store_true",
        help="Instantiate unpretrained architectures offline for smoke testing.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the pretrained model prefetch and verification CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    inspect_only = bool(args.list or args.info)
    cfg = bootstrap(create_dirs=not inspect_only)
    model_root = (
        args.model_root.expanduser().resolve()
        if args.model_root is not None
        else cfg.paths.model_root
    )
    registry = load_model_registry(repo_root=cfg.repo_root)

    if args.list:
        _print_list(registry)
        return 0

    if args.info:
        try:
            spec = registry.get(args.info)
        except KeyError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        _print_info(spec, model_root)
        return 0

    selected_names: list[str] = []
    if args.all_lightweight:
        selected_names.extend(spec.name for spec in registry.lightweight_models())
    if args.models:
        for raw_name in args.models:
            try:
                canonical = registry.resolve_name(raw_name)
            except KeyError as exc:
                print(str(exc), file=sys.stderr)
                return 2
            if canonical not in selected_names:
                selected_names.append(canonical)

    if not selected_names:
        parser.print_help()
        return 2

    failures = 0
    for model_name in selected_names:
        adapter = None
        try:
            t_load = time.perf_counter()
            adapter = load_model(
                model_name,
                device=args.device,
                precision=args.precision,
                pretrained=not args.no_pretrained,
                repo_root=cfg.repo_root,
                model_root=model_root,
            )
            load_ms = (time.perf_counter() - t_load) * 1000.0
            if args.skip_verify:
                print(
                    f"[ok] {adapter.spec.name} ({adapter.spec.library}, device={adapter.device}, "
                    f"precision={adapter.precision}, load={load_ms:.1f} ms, cache={adapter.weight_dir})"
                )
            else:
                summary = _verify_single_forward(adapter)
                print(
                    f"[ok] {adapter.spec.name} ({adapter.spec.library}, device={adapter.device}, "
                    f"precision={adapter.precision}, load={load_ms:.1f} ms, {summary})"
                )
        except Exception as exc:
            failures += 1
            print(f"[error] {model_name}: {exc}", file=sys.stderr)
        finally:
            if adapter is not None:
                adapter.unload()

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
