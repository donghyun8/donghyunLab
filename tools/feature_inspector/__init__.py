"""Feature, receptive field, CAM/attention, and object detection inspection tools."""

from tools.feature_inspector.cam import (
    AttentionMapResult,
    CAMResult,
    GradCAM,
    ViTAttentionVisualizer,
    overlay_heatmap_on_image,
    plot_cam_comparison,
    plot_vit_attention,
)
from tools.feature_inspector.detection_inspector import (
    DetectorStages,
    NMSComparisonResult,
    compare_pre_post_nms,
    extract_detector_stage_features,
    plot_detector_stages,
    plot_pre_post_nms,
    run_nms_comparison_from_candidates,
)
from tools.feature_inspector.hooks import (
    HookReport,
    LayerHookManager,
    TensorStats,
    compute_tensor_stats,
    plot_activation_stats,
    plot_distribution_grid,
    plot_gradient_norms,
)
from tools.feature_inspector.kernels import (
    extract_conv_kernels,
    extract_feature_maps,
    plot_conv_kernels,
    plot_feature_maps,
)
from tools.feature_inspector.receptive_field import (
    ERFResult,
    LayerRFSpec,
    compute_effective_rf,
    compute_theoretical_rf,
    plot_receptive_field,
)

__all__ = [
    "AttentionMapResult",
    "CAMResult",
    "DetectorStages",
    "ERFResult",
    "GradCAM",
    "HookReport",
    "LayerHookManager",
    "LayerRFSpec",
    "NMSComparisonResult",
    "TensorStats",
    "ViTAttentionVisualizer",
    "compare_pre_post_nms",
    "compute_effective_rf",
    "compute_tensor_stats",
    "compute_theoretical_rf",
    "extract_conv_kernels",
    "extract_detector_stage_features",
    "extract_feature_maps",
    "overlay_heatmap_on_image",
    "plot_activation_stats",
    "plot_cam_comparison",
    "plot_conv_kernels",
    "plot_detector_stages",
    "plot_distribution_grid",
    "plot_feature_maps",
    "plot_gradient_norms",
    "plot_pre_post_nms",
    "plot_receptive_field",
    "plot_vit_attention",
    "run_nms_comparison_from_candidates",
]
