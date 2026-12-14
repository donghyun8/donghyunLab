"""Unit tests for visualization toolchain, feature/detection/augmentation inspectors, and dataset browser."""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
for candidate in (str(REPO_ROOT), str(SRC_DIR)):
    if candidate not in sys.path:
        sys.path.insert(0, candidate)


def _tiny_cnn():
    import torch.nn as nn

    return nn.Sequential(
        nn.Conv2d(3, 8, kernel_size=3, stride=1, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(8, 12, kernel_size=3, stride=1, padding=1),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d((1, 1)),
        nn.Flatten(),
        nn.Linear(12, 4),
    )


def test_toolchain_tensorboard_onnx_profiler_and_open3d(tmp_path: Path) -> None:
    from cvwb.env import already_imported_ml_libs, bootstrap

    if not already_imported_ml_libs():
        bootstrap(create_dirs=True)

    import torch

    from cvwb.viz.toolchain import (
        MAX_SAFE_PROFILER_ACTIVE_STEPS,
        create_summary_writer,
        export_onnx_for_netron,
        log_scalars_dict,
        open3d_smoke_check,
        profile_model,
        render_point_cloud_projections,
    )

    runs_root = tmp_path / "runs"
    writer = create_summary_writer("unit_exp", run_name="run01", runs_root=runs_root)
    log_scalars_dict(writer, {"loss": 0.42, "acc": 0.91}, step=1, prefix="train")
    writer.flush()
    writer.close()
    tb_dir = runs_root / "tensorboard" / "unit_exp" / "run01"
    assert tb_dir.is_dir()
    assert any(tb_dir.iterdir())

    model = _tiny_cnn()
    sample = torch.randn(1, 3, 32, 32)
    onnx_path = export_onnx_for_netron(model, sample, model_name="tiny_cnn", runs_root=runs_root)
    assert onnx_path.is_file()
    assert onnx_path.stat().st_size > 100

    prof_result = profile_model(
        model,
        sample,
        run_name="tiny_prof",
        wait=1,
        warmup=1,
        active=2,
        runs_root=runs_root,
    )
    assert prof_result.trace_path.is_file()
    assert prof_result.total_steps == 4
    assert "ui.perfetto.dev" in prof_result.perfetto_instructions

    with pytest.raises(ValueError, match="MAX_SAFE_PROFILER_ACTIVE_STEPS"):
        profile_model(
            model,
            sample,
            active=MAX_SAFE_PROFILER_ACTIVE_STEPS + 1,
            runs_root=runs_root,
        )

    o3d_info = open3d_smoke_check()
    assert o3d_info["ok"] is True
    assert o3d_info["num_points"] == 512
    assert o3d_info["voxel_downsampled_points"] > 0

    pts = np.random.default_rng(0).normal(size=(100, 3)).astype(np.float32)
    pcd_png = tmp_path / "pcd_proj.png"
    fig = render_point_cloud_projections(pts, save_path=pcd_png)
    assert fig is not None
    assert pcd_png.is_file()


def test_layer_hook_manager_activations_gradients_weights_and_plots(tmp_path: Path) -> None:
    import torch

    from tools.feature_inspector.hooks import (
        LayerHookManager,
        plot_activation_stats,
        plot_distribution_grid,
        plot_gradient_norms,
    )

    model = _tiny_cnn()
    x = torch.randn(2, 3, 32, 32)

    with LayerHookManager(model, capture_gradients=True) as mgr:
        out = model(x)
        loss = out.sum()
        loss.backward()
        mgr.capture_weights()

    assert len(mgr.report.activations) >= 4
    assert len(mgr.report.gradients) >= 4
    assert len(mgr.report.weights) >= 2
    assert len(mgr._handles) == 0

    first_act = next(iter(mgr.report.activations.values()))
    assert 0.0 <= first_act.zero_ratio <= 1.0
    assert len(first_act.histogram_counts) == 32

    act_png = tmp_path / "act.png"
    grad_png = tmp_path / "grad.png"
    dist_png = tmp_path / "dist.png"
    assert plot_activation_stats(mgr.report, save_path=act_png) is not None
    assert plot_gradient_norms(mgr.report, save_path=grad_png) is not None
    assert plot_distribution_grid(mgr.report.weights, save_path=dist_png) is not None
    assert act_png.is_file() and grad_png.is_file() and dist_png.is_file()


def test_kernels_and_feature_maps(tmp_path: Path) -> None:
    import torch

    from tools.feature_inspector.kernels import (
        extract_conv_kernels,
        extract_feature_maps,
        plot_conv_kernels,
        plot_feature_maps,
    )

    model = _tiny_cnn()
    weights = extract_conv_kernels(model, layer_name="0")
    assert weights.shape == (8, 3, 3, 3)

    k_png = tmp_path / "kernels.png"
    f_png = tmp_path / "fmaps.png"
    assert plot_conv_kernels(model, layer_name="0", max_filters=8, save_path=k_png) is not None
    assert plot_conv_kernels(model, layer_name="3", max_filters=8) is not None

    fmap = extract_feature_maps(model, torch.randn(1, 3, 32, 32), layer_name="3")
    assert fmap.shape == (12, 16, 16)
    assert plot_feature_maps(fmap, max_channels=8, sort_by_energy=True, save_path=f_png) is not None
    assert k_png.is_file() and f_png.is_file()


def test_theoretical_and_effective_receptive_field(tmp_path: Path) -> None:
    import torch.nn as nn

    from tools.feature_inspector.receptive_field import (
        compute_effective_rf,
        compute_theoretical_rf,
        plot_receptive_field,
    )

    net = nn.Sequential(
        nn.Conv2d(3, 4, kernel_size=3, stride=1, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(4, 4, kernel_size=3, stride=1, padding=1),
        nn.ReLU(),
        nn.Conv2d(4, 4, kernel_size=3, stride=1, padding=2, dilation=2),
    )

    specs = compute_theoretical_rf(net, input_size=(32, 32))
    assert len(specs) == 4
    assert specs[0].rf == (3, 3) and specs[0].jump == (1, 1)
    assert specs[1].rf == (4, 4) and specs[1].jump == (2, 2)
    assert specs[2].rf == (8, 8) and specs[2].jump == (2, 2)
    assert specs[3].rf == (16, 16) and specs[3].jump == (2, 2)

    erf = compute_effective_rf(net, target_layer="5", input_shape=(3, 32, 32), num_samples=2)
    assert erf.heatmap.shape == (32, 32)
    assert float(erf.heatmap.min()) >= 0.0
    assert float(erf.heatmap.max()) <= 1.0 + 1e-5
    assert erf.energy_radii_px["r50"] > 0.0

    rf_png = tmp_path / "rf.png"
    assert plot_receptive_field(erf, trf_specs=specs, save_path=rf_png) is not None
    assert rf_png.is_file()


def test_grad_cam_and_vit_attention_rollout(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn

    from tools.feature_inspector.cam import (
        GradCAM,
        ViTAttentionVisualizer,
        plot_cam_comparison,
        plot_vit_attention,
    )

    cnn = _tiny_cnn()
    x = torch.randn(1, 3, 32, 32)
    cam = GradCAM(cnn, target_layer="3")
    res = cam.compute(x)
    assert res.heatmap.shape == (32, 32)
    assert float(res.heatmap.min()) >= 0.0
    assert float(res.heatmap.max()) <= 1.0 + 1e-5
    assert all(p.grad is None for p in cnn.parameters())

    with pytest.raises(ValueError, match="batch=1"):
        cam.compute(torch.randn(2, 3, 32, 32))

    rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
    cam_png = tmp_path / "cam.png"
    assert plot_cam_comparison(rgb, res, save_path=cam_png) is not None
    assert cam_png.is_file()

    class _MockAttention(nn.Module):
        def __init__(self, dim: int, num_heads: int) -> None:
            super().__init__()
            self.fused_attn = True
            self.num_heads = num_heads
            self.head_dim = dim // num_heads
            self.qkv = nn.Linear(dim, dim * 3)
            self.attn_drop = nn.Dropout(0.0)
            self.proj = nn.Linear(dim, dim)

        def forward(self, tokens: torch.Tensor) -> torch.Tensor:
            b, n, c = tokens.shape
            qkv = self.qkv(tokens).reshape(b, n, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            if self.fused_attn:
                out = nn.functional.scaled_dot_product_attention(q, k, v)
            else:
                attn = (q @ k.transpose(-2, -1)) * (self.head_dim ** -0.5)
                attn = self.attn_drop(attn.softmax(dim=-1))
                out = attn @ v
            return self.proj(out.transpose(1, 2).reshape(b, n, c))

    class _MockViT(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_prefix_tokens = 1
            self.patch_embed = nn.Conv2d(3, 16, kernel_size=8, stride=8)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, 16))
            self.blocks = nn.ModuleList([_MockAttention(16, 2), _MockAttention(16, 2)])
            self.head = nn.Linear(16, 4)

        def forward(self, img: torch.Tensor) -> torch.Tensor:
            patches = self.patch_embed(img).flatten(2).transpose(1, 2)
            cls = self.cls_token.expand(img.shape[0], -1, -1)
            tokens = torch.cat([cls, patches], dim=1)
            for blk in self.blocks:
                tokens = tokens + blk(tokens)
            return self.head(tokens[:, 0])

    vit = _MockViT()
    viz = ViTAttentionVisualizer(vit)
    attn_res = viz.compute(torch.randn(1, 3, 32, 32))
    assert attn_res.rollout_map.shape == (32, 32)
    assert attn_res.last_block_map.shape == (32, 32)
    assert attn_res.grid_size == (4, 4)
    assert attn_res.num_heads == 2
    assert len(attn_res.per_layer_maps) == 2
    assert all(blk.fused_attn is True for blk in vit.blocks)

    vit_png = tmp_path / "vit_attn.png"
    assert plot_vit_attention(rgb, attn_res, save_path=vit_png) is not None
    assert vit_png.is_file()


def test_detection_inspector_stages_and_pre_post_nms(tmp_path: Path) -> None:
    import torch
    import torch.nn as nn

    from tools.feature_inspector.detection_inspector import (
        extract_detector_stage_features,
        plot_detector_stages,
        plot_pre_post_nms,
        run_nms_comparison_from_candidates,
    )

    class _MockDetector(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone_conv = nn.Conv2d(3, 8, kernel_size=3, stride=2, padding=1)
            self.fpn_neck = nn.Conv2d(8, 8, kernel_size=3, stride=1, padding=1)
            self.detect_head = nn.Conv2d(8, 4, kernel_size=1)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            f1 = self.backbone_conv(x)
            f2 = self.fpn_neck(f1)
            return self.detect_head(f2)

    det = _MockDetector()
    stages = extract_detector_stage_features(det, torch.randn(1, 3, 64, 64))
    assert stages.backbone and stages.neck and stages.head
    stages_png = tmp_path / "det_stages.png"
    assert plot_detector_stages(stages, save_path=stages_png) is not None
    assert stages_png.is_file()

    boxes = np.array(
        [
            [10, 10, 50, 50],
            [12, 12, 52, 52],
            [11, 11, 49, 49],
            [80, 80, 120, 120],
            [82, 82, 118, 118],
        ],
        dtype=np.float32,
    )
    scores = np.array([0.92, 0.85, 0.60, 0.88, 0.20], dtype=np.float32)
    labels = np.array([1, 1, 1, 2, 2], dtype=np.int64)

    nms_res = run_nms_comparison_from_candidates(
        boxes_xyxy=boxes,
        scores=scores,
        labels=labels,
        score_threshold=0.25,
        iou_threshold=0.5,
    )
    assert nms_res.num_pre_nms == 5
    assert nms_res.num_post_nms == 2
    assert nms_res.suppression_ratio == pytest.approx(0.6)
    assert len(nms_res.sweep_stats) == 9

    img = np.zeros((140, 140, 3), dtype=np.uint8)
    nms_png = tmp_path / "nms.png"
    assert plot_pre_post_nms(img, nms_res, label_names={1: "cat", 2: "dog"}, save_path=nms_png) is not None
    assert nms_png.is_file()


def test_augmentation_inspector_boxes_masks_and_stats(tmp_path: Path) -> None:
    import albumentations as A

    from tools.augmentation_inspector.inspector import (
        build_inspection_pipeline,
        inspect_augmentation,
        plot_augmentation_comparison,
        summarize_augmentation_stats,
    )

    img = np.zeros((100, 100, 3), dtype=np.uint8)
    img[10:40, 10:40] = [220, 40, 40]
    img[65:95, 65:95] = [40, 220, 40]
    mask = np.zeros((100, 100), dtype=np.uint8)
    mask[10:40, 10:40] = 1

    bboxes = [
        [10.0, 10.0, 40.0, 40.0],
        [75.0, 75.0, 98.0, 98.0],
    ]
    labels = ["box_a", "box_b"]

    pipeline = build_inspection_pipeline(
        [
            A.Crop(x_min=0, y_min=0, x_max=60, y_max=60, p=1.0),
            A.HorizontalFlip(p=1.0),
        ],
        bbox_format="pascal_voc",
        min_visibility=0.2,
    )

    results = inspect_augmentation(
        image_rgb=img,
        transform=pipeline,
        bboxes=bboxes,
        labels=labels,
        mask=mask,
        bbox_format="pascal_voc",
        num_samples=2,
        base_seed=7,
    )
    assert len(results) == 2
    first = results[0]
    assert first.image.shape == (60, 60, 3)
    assert first.mask is not None and first.mask.shape == (60, 60)
    assert first.stats.num_original == 2
    assert first.stats.num_after == 1
    assert first.stats.num_dropped == 1
    assert first.stats.dropped_indices == (1,)
    assert first.labels == ("box_a",)

    summary = summarize_augmentation_stats(results)
    assert summary["drop_rate"] == pytest.approx(0.5)

    aug_png = tmp_path / "aug.png"
    fig = plot_augmentation_comparison(
        original_image=img,
        results=results,
        original_bboxes=bboxes,
        original_labels=labels,
        original_mask=mask,
        save_path=aug_png,
    )
    assert fig is not None
    assert aug_png.is_file()


def test_dataset_browser_local_parsers_and_launch_tools_dry_run(tmp_path: Path) -> None:
    from scripts.launch_tools import main as launch_tools_main
    from tools.dataset_browser.loader import (
        parse_cifar10_records,
        parse_coco2017_val_records,
        parse_imagenette_records,
    )

    data_root = tmp_path / "datasets"
    cache_root = tmp_path / "cache"

    cifar_dir = data_root / "cifar10" / "cifar-10-batches-py"
    cifar_dir.mkdir(parents=True)
    with (cifar_dir / "batches.meta").open("wb") as handle:
        pickle.dump({"label_names": ["airplane", "automobile"]}, handle)
    flat_imgs = np.zeros((2, 3072), dtype=np.uint8)
    with (cifar_dir / "test_batch").open("wb") as handle:
        pickle.dump(
            {"data": flat_imgs, "labels": [0, 1], "filenames": ["a.png", "b.png"]},
            handle,
        )
    cifar_recs = parse_cifar10_records(data_root, cache_root / "mat", split="test", max_samples=2)
    assert len(cifar_recs) == 2
    assert cifar_recs[0]["label"] == "airplane"
    assert cifar_recs[0]["filepath"].is_file()

    im_dir = data_root / "imagenette" / "imagenette2-320" / "val" / "n01440764"
    im_dir.mkdir(parents=True)
    Image.new("RGB", (32, 32), color=(10, 20, 30)).save(im_dir / "sample.jpg")
    im_recs = parse_imagenette_records(data_root, split="val")
    assert len(im_recs) == 1
    assert im_recs[0]["label"] == "tench"

    coco_imgs = data_root / "coco" / "val2017"
    coco_anns = data_root / "coco" / "annotations"
    coco_imgs.mkdir(parents=True)
    coco_anns.mkdir(parents=True)
    Image.new("RGB", (100, 50), color=(40, 50, 60)).save(coco_imgs / "000001.jpg")
    with (coco_anns / "instances_val2017.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "categories": [{"id": 1, "name": "person"}],
                "images": [{"id": 1, "file_name": "000001.jpg", "width": 100, "height": 50}],
                "annotations": [
                    {"id": 10, "image_id": 1, "category_id": 1, "bbox": [10, 5, 20, 10], "area": 200, "iscrowd": 0}
                ],
            },
            handle,
        )
    coco_recs = parse_coco2017_val_records(data_root, max_samples=5)
    assert len(coco_recs) == 1
    assert coco_recs[0]["detections"][0]["label"] == "person"
    assert coco_recs[0]["detections"][0]["bounding_box"] == pytest.approx([0.1, 0.1, 0.2, 0.2])

    dummy_onnx = tmp_path / "dummy.onnx"
    dummy_onnx.write_bytes(b"onnx")
    assert launch_tools_main(["tensorboard", "--dry-run", "--logdir", str(tmp_path / "tb")]) == 0
    assert launch_tools_main(["netron", "--dry-run", "--model", str(dummy_onnx)]) == 0
    assert launch_tools_main(["jupyter", "--dry-run", "--notebook-dir", str(tmp_path)]) == 0
    assert launch_tools_main(["perfetto"]) == 0


def test_detector_inspector_integration_with_model_zoo_yolo_offline() -> None:
    from cvwb.models import load_model
    from tools.feature_inspector.detection_inspector import (
        compare_pre_post_nms,
        extract_detector_stage_features,
    )

    img = Image.fromarray(np.full((128, 128, 3), 120, dtype=np.uint8), mode="RGB")
    for model_name, expected_arch in (
        ("yolo11n", "yolo"),
        ("fasterrcnn_resnet50_fpn_v2", "faster_rcnn"),
        ("detr_resnet50", "detr"),
    ):
        adapter = load_model(model_name, device="cpu", precision="fp32", pretrained=False)
        try:
            stages = extract_detector_stage_features(adapter, img)
            assert stages.architecture == expected_arch
            assert stages.backbone, f"{model_name} backbone stages unexpectedly empty"
            assert stages.neck, f"{model_name} neck stages unexpectedly empty"
            assert stages.head, f"{model_name} head stages unexpectedly empty"

            if model_name in ("yolo11n", "fasterrcnn_resnet50_fpn_v2"):
                nms_res = compare_pre_post_nms(
                    adapter,
                    img,
                    score_threshold=0.25,
                    iou_threshold=0.5,
                    pre_nms_score_floor=0.0,
                    max_pre_nms=50,
                )
                assert nms_res.architecture == expected_arch
                assert nms_res.num_pre_nms > 0
                assert nms_res.num_post_nms <= nms_res.num_pre_nms
                if model_name == "fasterrcnn_resnet50_fpn_v2":
                    assert float(nms_res.pre_nms_boxes_xyxy.min()) >= -1e-3
                    assert float(nms_res.pre_nms_boxes_xyxy.max()) <= 128.0 + 1e-3
        finally:
            adapter.unload()


def test_layer_hook_manager_inplace_relu_resnet18_regression() -> None:
    import torch
    import torchvision.models as tv_models

    from tools.feature_inspector.hooks import LayerHookManager

    model = tv_models.resnet18(weights=None)
    x = torch.randn(1, 3, 64, 64)
    with LayerHookManager(model, capture_gradients=True) as mgr:
        out = model(x)
        out.sum().backward()

    assert len(mgr.report.activations) > 10
    assert len(mgr.report.gradients) > 10
    assert all(stat.l2_norm >= 0.0 for stat in mgr.report.gradients.values())


def test_theoretical_rf_mobilenet_v3_ignores_se_global_pool() -> None:
    import torchvision.models as tv_models

    from tools.feature_inspector.receptive_field import compute_theoretical_rf

    model = tv_models.mobilenet_v3_large(weights=None)
    specs = compute_theoretical_rf(model, input_size=(224, 224))
    assert len(specs) > 15
    assert specs[-1].layer_type == "GlobalAvgPool2d"
    assert specs[-2].output_size == (7, 7)
    assert specs[-2].rf[0] > 100
