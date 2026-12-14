"""CLI for registering local datasets into FiftyOne and launching the browser UI."""

from __future__ import annotations

import argparse
import gc
from typing import Sequence

from cvwb.env import bootstrap, resolve_device
from tools.dataset_browser.loader import (
    DatasetBrowserLoader,
    attach_model_predictions,
    launch_fiftyone_app,
    list_registered_datasets,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Register local CV workbench datasets into FiftyOne and browse GT vs model predictions."
    )
    parser.add_argument(
        "--dataset",
        choices=("cifar10", "imagenette_320", "coco2017_val"),
        help="Local dataset to register and open in FiftyOne.",
    )
    parser.add_argument("--name", default=None, help="Custom FiftyOne dataset name.")
    parser.add_argument("--split", default=None, help="Dataset split (e.g. test, val, train).")
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of samples to register (defaults to 500 for CIFAR-10 / COCO).",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=None,
        help="Optional class filter for COCO 2017 val.",
    )
    parser.add_argument("--overwrite", action="store_true", help="Recreate dataset if it already exists.")
    parser.add_argument("--list", action="store_true", help="List FiftyOne datasets in the local database.")
    parser.add_argument(
        "--predict-models",
        nargs="+",
        default=None,
        help="Registered model_zoo names to evaluate sequentially and attach as prediction fields.",
    )
    parser.add_argument("--score-threshold", type=float, default=0.25, help="Detection confidence threshold.")
    parser.add_argument("--device", default="auto", help="Inference device for --predict-models (auto/cuda/cpu).")
    parser.add_argument("--profile", default=None, help="Hardware profile override.")
    parser.add_argument("--port", type=int, default=5151, help="FiftyOne App port.")
    parser.add_argument("--address", default="127.0.0.1", help="FiftyOne App bind address.")
    parser.add_argument("--remote", action="store_true", help="Start FiftyOne in remote mode without opening a browser.")
    parser.add_argument("--no-launch", action="store_true", help="Register/attach only without launching the FiftyOne App.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    bootstrap(profile=args.profile, create_dirs=True)

    if args.list:
        names = list_registered_datasets(profile=args.profile)
        if not names:
            print("No FiftyOne datasets currently registered.")
        else:
            for name in names:
                print(name)
        if not args.dataset:
            return 0

    if not args.dataset:
        parser.error("Specify --dataset {cifar10,imagenette_320,coco2017_val} or --list.")

    loader = DatasetBrowserLoader(profile=args.profile)
    dataset, result = loader.register(
        dataset_key=args.dataset,
        dataset_name=args.name,
        split=args.split,
        max_samples=args.max_samples,
        classes=args.classes,
        overwrite=args.overwrite,
    )
    status = "reused existing" if result.reused_existing else "registered"
    print(
        f"[FiftyOne] {status} '{result.dataset_name}' "
        f"({result.num_samples} samples, source={result.source_dir})"
    )

    if args.predict_models:
        from cvwb.models import load_model

        device = resolve_device(args.device)
        for model_name in args.predict_models:
            adapter = load_model(model_name, device=device, precision="fp32", pretrained=True)
            try:
                count = attach_model_predictions(
                    dataset=dataset,
                    adapter=adapter,
                    score_threshold=args.score_threshold,
                    max_samples=args.max_samples,
                    profile=args.profile,
                )
                print(f"[FiftyOne] attached predictions for '{model_name}' to {count} samples.")
            finally:
                adapter.unload()
                del adapter
                gc.collect()
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    if not args.no_launch:
        print(f"[FiftyOne] launching app at http://{args.address}:{args.port} (Ctrl+C to exit)")
        launch_fiftyone_app(
            dataset=dataset,
            port=args.port,
            address=args.address,
            remote=args.remote,
            wait=True,
            profile=args.profile,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
