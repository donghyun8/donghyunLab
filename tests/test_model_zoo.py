"""Unit and smoke tests for model_zoo/registry.yaml and cvwb.models adapters."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest
import yaml

from cvwb.config import find_repo_root
from cvwb.models import (
    ClassificationOutput,
    DetectionOutput,
    FP16InferenceError,
    TorchvisionClassificationAdapter,
    get_model_spec,
    list_models,
    load_model,
    load_model_registry,
)


def _write_yaml(path: Path, payload: dict[str, Any]) -> Path:
    path.write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    return path


def _minimal_valid_model_entry(name: str = "demo_cls", **overrides: Any) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "name": name,
        "task": "classification",
        "library": "torchvision",
        "model_id": "resnet18",
        "weights": "ResNet18_Weights.DEFAULT",
        "input_size": [224, 224],
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "color_format": "RGB",
        "num_classes": 1000,
        "output_schema": "ClassificationOutput",
        "estimated_vram_mb": 180,
        "fp16_verified": True,
        "cache_subdir": "torchvision",
        "reference": "https://example.invalid/resnet18",
    }
    entry.update(overrides)
    return entry


def test_model_registry_schema_and_expected_models() -> None:
    registry = load_model_registry()
    assert registry.schema_version == "1.0"

    expected_models = {
        "resnet18",
        "resnet50",
        "mobilenet_v3_large",
        "fasterrcnn_resnet50_fpn_v2",
        "vit_base_patch16_224",
        "timm_resnet50",
        "yolo11n",
        "yolov8n",
        "detr_resnet50",
    }
    assert expected_models.issubset(set(registry.models.keys()))

    libraries_present = {spec.library for spec in registry.models.values()}
    assert libraries_present == {"torchvision", "timm", "ultralytics", "huggingface"}

    assert set(list_models(task="classification")) >= {
        "resnet18",
        "resnet50",
        "mobilenet_v3_large",
        "vit_base_patch16_224",
        "timm_resnet50",
    }
    assert set(list_models(task="detection")) >= {
        "fasterrcnn_resnet50_fpn_v2",
        "yolo11n",
        "yolov8n",
        "detr_resnet50",
    }

    fasterrcnn = get_model_spec("fasterrcnn_resnet50_fpn_v2")
    assert fasterrcnn.fp16_verified is False
    assert fasterrcnn.fp16_notes
    assert fasterrcnn.input_size is None

    detr = get_model_spec("detr_resnet50")
    assert detr.fp16_verified is False
    assert detr.fp16_notes
    assert detr.model_id == "facebook/detr-resnet-50"

    yolo11n = get_model_spec("yolo11n")
    assert yolo11n.cache_subdir == "ultralytics"
    assert yolo11n.weights == "yolo11n.pt"
    assert yolo11n.fp16_verified is True

    lightweight_names = {spec.name for spec in registry.lightweight_models()}
    assert {"resnet18", "mobilenet_v3_large", "timm_resnet50", "yolo11n"}.issubset(lightweight_names)


def test_model_registry_validation_rejects_invalid_entries(tmp_path: Path) -> None:
    missing_field = _minimal_valid_model_entry()
    del missing_field["estimated_vram_mb"]
    p1 = _write_yaml(tmp_path / "missing.yaml", {"schema_version": "1.0", "models": {"demo_cls": missing_field}})
    with pytest.raises(ValueError, match="missing required fields"):
        load_model_registry(registry_path=p1)

    mismatched_schema = _minimal_valid_model_entry(task="detection", output_schema="ClassificationOutput")
    p2 = _write_yaml(
        tmp_path / "mismatch.yaml",
        {"schema_version": "1.0", "models": {"demo_cls": mismatched_schema}},
    )
    with pytest.raises(ValueError, match="does not match task"):
        load_model_registry(registry_path=p2)

    bad_std = _minimal_valid_model_entry(std=[0.2, 0.0, 0.2])
    p3 = _write_yaml(tmp_path / "bad_std.yaml", {"schema_version": "1.0", "models": {"demo_cls": bad_std}})
    with pytest.raises(ValueError, match="entries must be > 0"):
        load_model_registry(registry_path=p3)

    bad_cache = _minimal_valid_model_entry(cache_subdir="../escape")
    p4 = _write_yaml(tmp_path / "bad_cache.yaml", {"schema_version": "1.0", "models": {"demo_cls": bad_cache}})
    with pytest.raises(ValueError, match="unsafe path"):
        load_model_registry(registry_path=p4)

    bad_fp16 = _minimal_valid_model_entry(fp16_verified="yes")
    p5 = _write_yaml(tmp_path / "bad_fp16.yaml", {"schema_version": "1.0", "models": {"demo_cls": bad_fp16}})
    with pytest.raises(ValueError, match="must be a boolean"):
        load_model_registry(registry_path=p5)

    dup_alias_a = _minimal_valid_model_entry("model_a", aliases=["shared_alias"])
    dup_alias_b = _minimal_valid_model_entry("model_b", aliases=["shared_alias"])
    p6 = _write_yaml(
        tmp_path / "dup_alias.yaml",
        {"schema_version": "1.0", "models": {"model_a": dup_alias_a, "model_b": dup_alias_b}},
    )
    with pytest.raises(ValueError, match="duplicate or conflicting alias"):
        load_model_registry(registry_path=p6)

    bad_crop = _minimal_valid_model_entry(crop_pct=1.5)
    p7 = _write_yaml(tmp_path / "bad_crop.yaml", {"schema_version": "1.0", "models": {"demo_cls": bad_crop}})
    with pytest.raises(ValueError, match="crop_pct"):
        load_model_registry(registry_path=p7)


def test_models_package_lazy_import_isolation() -> None:
    code = (
        "import sys; "
        "import cvwb.models; "
        "heavy = ['torch', 'torchvision', 'timm', 'ultralytics', 'transformers']; "
        "loaded = [m for m in heavy if m in sys.modules]; "
        "assert not loaded, f'Unexpected eager imports: {loaded}'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(find_repo_root()),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_weight_cache_path_isolation(tmp_path: Path) -> None:
    model_root = tmp_path / "weights"
    for spec in load_model_registry().models.values():
        wdir = spec.weight_dir(model_root)
        assert wdir == (model_root / spec.cache_subdir).resolve()
        assert wdir.is_relative_to(model_root.resolve())

    yolo_spec = get_model_spec("yolo11n")
    assert yolo_spec.ultralytics_weight_path(model_root) == (model_root / "ultralytics" / "yolo11n.pt").resolve()


def test_invalid_precision_and_cpu_fp16_fallback(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unsupported precision"):
        load_model("resnet18", device="cpu", precision="fp8", pretrained=False, model_root=tmp_path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        adapter = load_model("resnet18", device="cpu", precision="fp16", pretrained=False, model_root=tmp_path)
    try:
        assert adapter.device == "cpu"
        assert adapter.precision == "fp32"
        assert any(
            issubclass(w.category, RuntimeWarning) and "falling back to 'fp32'" in str(w.message)
            for w in caught
        )
    finally:
        adapter.unload()


def test_torchvision_classifier_offline_contract_and_preprocessing(tmp_path: Path) -> None:
    import numpy as np
    import torch
    from PIL import Image

    adapter = load_model("resnet18", device="cpu", precision="fp32", pretrained=False, model_root=tmp_path)
    try:
        assert adapter.spec.name == "resnet18"
        assert isinstance(adapter.nn_module, torch.nn.Module)
        assert adapter.device == "cpu"
        assert adapter.precision == "fp32"
        assert adapter.weight_dir == (tmp_path / "torch").resolve()

        pil_img = Image.new("RGB", (120, 90), color=(255, 0, 128))
        batch_pil = adapter.preprocess(pil_img)
        assert isinstance(batch_pil, torch.Tensor)
        assert batch_pil.shape == (1, 3, 224, 224)
        expected_r = (1.0 - adapter.spec.mean[0]) / adapter.spec.std[0]
        expected_g = (0.0 - adapter.spec.mean[1]) / adapter.spec.std[1]
        assert torch.allclose(batch_pil[0, 0], torch.full((224, 224), expected_r), atol=1e-4)
        assert torch.allclose(batch_pil[0, 1], torch.full((224, 224), expected_g), atol=1e-4)

        np_img = np.full((64, 64, 3), 128, dtype=np.uint8)
        batch_two = adapter.preprocess([pil_img, np_img])
        assert batch_two.shape == (2, 3, 224, 224)

        out = adapter.predict(pil_img, topk=5)
        assert isinstance(out, ClassificationOutput)
        assert out.logits.shape == (1, 1000)
        assert out.probs.shape == (1, 1000)
        assert torch.allclose(out.probs.sum(dim=-1), torch.ones(1), atol=1e-4)
        assert out.topk_indices.shape == (1, 5)
        assert out.topk_scores.shape == (1, 5)
        assert len(out.topk_labels) == 1 and len(out.topk_labels[0]) == 5
        assert all(isinstance(lbl, str) and lbl for lbl in out.topk_labels[0])
    finally:
        adapter.unload()

    assert adapter.is_loaded is False
    with pytest.raises(RuntimeError, match="unloaded"):
        _ = adapter.nn_module
    with pytest.raises(RuntimeError, match="unloaded"):
        adapter.predict(pil_img)


def test_timm_classifier_offline_contract_and_vit_normalization(tmp_path: Path) -> None:
    import torch
    from PIL import Image

    img1 = Image.new("RGB", (256, 256), color=(64, 128, 192))
    img2 = Image.new("RGB", (200, 180), color=(200, 100, 50))

    with load_model("timm_resnet50", device="cpu", precision="fp32", pretrained=False, model_root=tmp_path) as adapter:
        assert isinstance(adapter.nn_module, torch.nn.Module)
        assert adapter.weight_dir == (tmp_path / "timm").resolve()
        out = adapter.predict([img1, img2], topk=3)
        assert isinstance(out, ClassificationOutput)
        assert out.logits.shape == (2, 1000)
        assert out.topk_indices.shape == (2, 3)
        assert len(out.topk_labels) == 2

    with load_model(
        "vit_base_patch16_224", device="cpu", precision="fp32", pretrained=False, model_root=tmp_path
    ) as vit_adapter:
        mid_gray = torch.full((3, 224, 224), 0.5, dtype=torch.float32)
        norm_tensor = vit_adapter.preprocess(mid_gray)
        assert norm_tensor.shape == (1, 3, 224, 224)
        assert torch.allclose(norm_tensor, torch.zeros_like(norm_tensor), atol=1e-5)


def test_torchvision_detector_offline_contract(tmp_path: Path) -> None:
    import torch
    from PIL import Image

    img1 = Image.new("RGB", (160, 120), color=(100, 150, 200))
    img2 = Image.new("RGB", (128, 128), color=(50, 80, 110))

    with load_model(
        "fasterrcnn_resnet50_fpn_v2", device="cpu", precision="fp32", pretrained=False, model_root=tmp_path
    ) as adapter:
        assert isinstance(adapter.nn_module, torch.nn.Module)
        preprocessed = adapter.preprocess([img1, img2])
        assert isinstance(preprocessed, list) and len(preprocessed) == 2
        assert preprocessed[0].shape == (3, 120, 160)
        assert preprocessed[1].shape == (3, 128, 128)

        single_out = adapter.predict(img1, score_threshold=0.5)
        assert isinstance(single_out, DetectionOutput)
        assert single_out.boxes_xyxy.ndim == 2 and single_out.boxes_xyxy.shape[1] == 4
        assert single_out.scores.ndim == 1
        assert single_out.labels.ndim == 1
        assert len(single_out.label_names) == int(single_out.scores.shape[0])
        assert isinstance(single_out.raw_outputs, dict)

        batch_out = adapter.predict([img1, img2], score_threshold=0.5)
        assert isinstance(batch_out, list) and len(batch_out) == 2
        assert all(isinstance(item, DetectionOutput) for item in batch_out)


def test_classification_aspect_preserving_crop_and_already_normalized(tmp_path: Path) -> None:
    import numpy as np
    import torch

    with load_model("resnet18", device="cpu", precision="fp32", pretrained=False, model_root=tmp_path) as adapter:
        rect = np.zeros((200, 400, 3), dtype=np.uint8)
        rect[:, :100, 0] = 255
        rect[:, 300:, 0] = 255
        rect[:, 100:300, 1] = 255

        cropped = adapter.preprocess(rect)
        assert cropped.shape == (1, 3, 224, 224)
        expected_r_zero = (0.0 - adapter.spec.mean[0]) / adapter.spec.std[0]
        expected_g_one = (1.0 - adapter.spec.mean[1]) / adapter.spec.std[1]
        assert torch.allclose(cropped[0, 0], torch.full((224, 224), expected_r_zero), atol=1e-4)
        assert torch.allclose(cropped[0, 1], torch.full((224, 224), expected_g_one), atol=1e-4)

        bright_norm = torch.tensor(
            [
                (1.0 - adapter.spec.mean[0]) / adapter.spec.std[0],
                (1.0 - adapter.spec.mean[1]) / adapter.spec.std[1],
                (1.0 - adapter.spec.mean[2]) / adapter.spec.std[2],
            ],
            dtype=torch.float32,
        ).view(3, 1, 1).expand(3, 224, 224).clone()
        assert float(bright_norm.max().item()) > 2.5

        passthrough = adapter.preprocess(bright_norm, already_normalized=True)
        assert passthrough.shape == (1, 3, 224, 224)
        assert torch.allclose(passthrough[0], bright_norm, atol=1e-6)

        pred = adapter.predict(bright_norm, topk=3, already_normalized=True)
        assert isinstance(pred, ClassificationOutput)
        assert pred.logits.shape == (1, 1000)


def test_ultralytics_detector_offline_contract_and_no_cwd_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import torch
    from PIL import Image

    from cvwb.config import load_config

    work_cwd = tmp_path / "isolated_cwd"
    work_cwd.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(work_cwd)

    model_root = tmp_path / "weights"
    cfg = load_config(apply_env=False, create_dirs=False)
    settings_file = cfg.paths.yolo_config_dir / "settings.json"
    img = Image.new("RGB", (320, 240), color=(90, 120, 150))

    with load_model("yolo11n", device="cpu", precision="fp32", pretrained=False, model_root=model_root) as adapter:
        assert isinstance(adapter.nn_module, torch.nn.Module)
        assert adapter.weight_dir == (model_root / "ultralytics").resolve()

        preprocessed = adapter.preprocess(img)
        assert isinstance(preprocessed, torch.Tensor)
        assert preprocessed.shape == (1, 3, 640, 640)

        out = adapter.predict(img, score_threshold=0.25)
        assert isinstance(out, DetectionOutput)
        assert out.boxes_xyxy.ndim == 2 and out.boxes_xyxy.shape[1] == 4
        assert len(out.label_names) == int(out.scores.shape[0])

        batch_out = adapter.predict([img, img], score_threshold=0.25)
        assert isinstance(batch_out, list) and len(batch_out) == 2

    assert list(work_cwd.glob("*.pt")) == []
    assert not (work_cwd / "runs").exists()
    if settings_file.is_file():
        saved = json.loads(settings_file.read_text(encoding="utf-8"))
        assert str(model_root) not in str(saved.get("weights_dir", ""))


def test_huggingface_detr_offline_contract(tmp_path: Path) -> None:
    import torch
    from PIL import Image

    img = Image.new("RGB", (192, 160), color=(70, 110, 150))
    with load_model(
        "detr_resnet50", device="cpu", precision="fp32", pretrained=False, model_root=tmp_path
    ) as adapter:
        assert isinstance(adapter.nn_module, torch.nn.Module)
        assert adapter.weight_dir == (tmp_path / "huggingface" / "hub").resolve()

        encoded = adapter.preprocess(img)
        assert isinstance(encoded, dict)
        assert "pixel_values" in encoded
        assert "pixel_mask" in encoded

        out = adapter.predict(img, score_threshold=0.5)
        assert isinstance(out, DetectionOutput)
        assert out.boxes_xyxy.ndim == 2 and out.boxes_xyxy.shape[1] == 4
        assert out.scores.ndim == 1
        assert out.labels.ndim == 1
        assert len(out.label_names) == int(out.scores.shape[0])
        assert isinstance(out.raw_outputs, dict)


def test_fp16_non_finite_output_raises_fp16_inference_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import torch
    from PIL import Image

    class _NaNModule(torch.nn.Module):
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.full((x.shape[0], 10), float("nan"), dtype=torch.float32)

    spec = get_model_spec("resnet18")
    adapter = TorchvisionClassificationAdapter(
        spec,
        _NaNModule(),
        device="cpu",
        precision="fp16",
        weight_dir=tmp_path,
    )
    monkeypatch.setattr(adapter, "_use_cuda_fp16", lambda: True)
    monkeypatch.setattr(adapter, "_autocast_context", lambda: _NullContext())

    img = Image.new("RGB", (64, 64), color=(128, 128, 128))
    with pytest.raises(FP16InferenceError, match="non-finite"):
        adapter.predict(img)


class _NullContext:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *_: Any) -> None:
        return None


def test_prefetch_cli_list_and_info(capsys: pytest.CaptureFixture[str]) -> None:
    script_path = find_repo_root() / "scripts" / "prefetch_model.py"
    spec = importlib.util.spec_from_file_location("prefetch_model_cli", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    rc_list = module.main(["--list"])
    assert rc_list == 0
    captured_list = capsys.readouterr().out
    assert "resnet18" in captured_list
    assert "yolo11n" in captured_list
    assert "detr_resnet50" in captured_list

    rc_info = module.main(["--info", "yolo11n"])
    assert rc_info == 0
    captured_info = capsys.readouterr().out
    assert "yolo11n.pt" in captured_info
    assert "ultralytics" in captured_info

    rc_missing = module.main(["--info", "nonexistent_model"])
    assert rc_missing == 2


@pytest.mark.slow
def test_pretrained_smoke_download_and_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    work_cwd = tmp_path / "cwd"
    work_cwd.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(work_cwd)

    model_root = tmp_path / "weights"
    img = Image.new("RGB", (224, 224), color=(128, 128, 128))

    with load_model("resnet18", device="cpu", precision="fp32", pretrained=True, model_root=model_root) as cls_adapter:
        out = cls_adapter.predict(img, topk=5)
        assert isinstance(out, ClassificationOutput)
        assert any((model_root / "torch").rglob("*.pth"))

    with load_model("yolo11n", device="cpu", precision="fp32", pretrained=True, model_root=model_root) as det_adapter:
        det = det_adapter.predict(img, score_threshold=0.25)
        assert isinstance(det, DetectionOutput)
        assert (model_root / "ultralytics" / "yolo11n.pt").is_file()

    assert list(work_cwd.glob("*.pt")) == []
    assert not (work_cwd / "runs").exists()


@pytest.mark.cuda
def test_cuda_fp16_autocast_smoke(tmp_path: Path) -> None:
    import torch
    from PIL import Image

    if not torch.cuda.is_available():
        pytest.skip("CUDA device is not available")

    img = Image.new("RGB", (224, 224), color=(100, 140, 180))
    with load_model("resnet18", device="cuda", precision="fp16", pretrained=False, model_root=tmp_path) as adapter:
        assert adapter.device.startswith("cuda")
        assert adapter.precision == "fp16"
        out = adapter.predict(img, topk=5)
        assert isinstance(out, ClassificationOutput)
        assert bool(torch.isfinite(out.logits).all().item())
