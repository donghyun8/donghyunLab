"""Command-line interface for inspecting and downloading official datasets."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from cvwb.datasets import (
    ConfirmationRequiredError,
    DatasetDownloader,
    DatasetRegistry,
    DatasetSpec,
    DownloadError,
    SplitSpec,
    load_registry,
)
from cvwb.env import bootstrap


def _format_mib(size_mib: float) -> str:
    if size_mib >= 1024.0:
        return f"{size_mib / 1024.0:.2f} GiB"
    return f"{size_mib:.1f} MiB"


def _print_list(registry: DatasetRegistry) -> None:
    header = (
        f"{'ID':<16} {'Backend':<13} {'Priority':<8} {'Default Splits':<32} "
        f"{'Total Size':>11}  {'Partial'}"
    )
    print(header)
    print("-" * len(header))
    for spec in registry.datasets.values():
        defaults = [s.name for s in spec.default_splits()]
        default_text = ", ".join(defaults) if defaults else "-"
        total_mib = sum(s.compressed_size_mib for s in spec.splits.values())
        partial = "yes" if spec.partial_download_supported else "no"
        print(
            f"{spec.id:<16} {spec.download_backend:<13} {spec.priority:<8} "
            f"{default_text:<32} {_format_mib(total_mib):>11}  {partial}"
        )


def _print_info(spec: DatasetSpec, data_root: Path) -> None:
    print(f"Dataset ID:       {spec.id}")
    print(f"Name:             {spec.name} ({spec.version})")
    print(f"Homepage:         {spec.homepage}")
    print(f"Tasks:            {', '.join(spec.tasks)}")
    print(f"Backend:          {spec.download_backend}")
    print(f"Priority:         {spec.priority}")
    print(f"Partial Download: {'yes' if spec.partial_download_supported else 'no'}")
    print(f"License:          {spec.license}")
    print(f"License URL:      {spec.license_url}")
    print(f"Redistributable:  {'yes' if spec.redistribution_allowed else 'no'}")
    print(f"Storage Dir:      {spec.dataset_dir(data_root)}")
    print(f"Citation:         {spec.citation}")
    print("\nSplits:")
    for split in spec.splits.values():
        alias_str = f" (aliases: {', '.join(split.aliases)})" if split.aliases else ""
        default_mark = " [default]" if split.default_download else ""
        checksum_info = f"{split.checksum_type}:{split.checksum[:12]}..." if split.checksum else "none"
        size_str = f"{split.size_bytes:,} B" if split.size_bytes is not None else "dynamic"
        print(
            f"  - {split.name}{alias_str}{default_mark}: {_format_mib(split.compressed_size_mib)} "
            f"({size_str}), extract={split.extract_mode}, checksum={checksum_info}"
        )
        print(f"    {split.description}")


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for the dataset download CLI."""
    parser = argparse.ArgumentParser(
        prog="download_dataset.py",
        description="Inspect, verify, and download registered official CV datasets.",
    )
    parser.add_argument(
        "dataset_id",
        nargs="?",
        help="Dataset ID from datasets/registry.yaml (e.g. cifar10, coco2017, bop_lm).",
    )
    parser.add_argument("--list", action="store_true", help="List all registered datasets.")
    parser.add_argument("--info", metavar="DATASET_ID", help="Show detailed metadata for one dataset.")
    parser.add_argument(
        "--priority",
        action="store_true",
        help="Select all default_download priority datasets defined in datasets/registry.yaml.",
    )
    parser.add_argument(
        "--splits",
        nargs="+",
        metavar="SPLIT",
        help="Specific split names or aliases to download for dataset_id.",
    )
    parser.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Confirm downloads exceeding the size confirmation threshold.",
    )
    parser.add_argument(
        "--threshold-gib",
        type=float,
        default=2.0,
        help="Size threshold in GiB requiring --yes confirmation (default: 2.0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned downloads and footprints without touching network or disk.",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify local archives and manifests without downloading.",
    )
    parser.add_argument(
        "--no-extract",
        action="store_true",
        help="Download and verify archives without extracting them.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and re-extract even if already verified in the manifest.",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        metavar="CLASS",
        help="Optional class filter for FiftyOne Zoo datasets (e.g. open_images_v7).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum sample count for FiftyOne Zoo partial downloads.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override configured dataset root directory.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Disable tqdm progress bars.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the dataset downloader CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    cfg = bootstrap(create_dirs=not args.dry_run and not args.verify_only)
    data_root = args.data_root.expanduser().resolve() if args.data_root else cfg.paths.data_root
    registry = load_registry(repo_root=cfg.repo_root)

    if args.list:
        _print_list(registry)
        return 0

    if args.info:
        try:
            spec = registry.get(args.info)
        except KeyError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        _print_info(spec, data_root)
        return 0

    selections: list[tuple[DatasetSpec, list[SplitSpec]]] = []
    if args.priority:
        selections = registry.priority_selections()
    elif args.dataset_id:
        try:
            spec = registry.get(args.dataset_id)
            splits = spec.expand_splits(args.splits)
        except KeyError as exc:
            print(str(exc), file=sys.stderr)
            return 2
        selections = [(spec, splits)]
    else:
        parser.print_help()
        return 2

    threshold_bytes = int(args.threshold_gib * 1024 * 1024 * 1024)
    downloader = DatasetDownloader(
        registry=registry,
        data_root=data_root,
        confirm_threshold_bytes=threshold_bytes,
        progress=not args.quiet,
    )

    plan = downloader.build_plan(selections)
    print(
        f"Selected {len(plan.items)} split(s) | "
        f"compressed ~{plan.total_compressed_bytes / (1024**2):.1f} MiB | "
        f"extracted ~{plan.total_uncompressed_bytes / (1024**2):.1f} MiB | "
        f"data_root={data_root}"
    )

    try:
        results = downloader.execute(
            selections,
            yes=args.yes,
            dry_run=args.dry_run,
            verify_only=args.verify_only,
            extract=not args.no_extract,
            force=args.force,
            classes=args.classes,
            max_samples=args.max_samples,
        )
    except ConfirmationRequiredError as exc:
        print(f"Confirmation required: {exc}", file=sys.stderr)
        return 3
    except DownloadError as exc:
        print(f"Download error: {exc}", file=sys.stderr)
        return 1

    failures = 0
    for result in results:
        print(f"[{result.status}] {result.dataset_id}/{result.split_name}: {result.message}")
        if result.status == "missing_or_invalid":
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
