"""Pretrained model registry and unified multi-library inference adapters."""

from cvwb.models.adapters import (
    BaseModelAdapter,
    ClassificationOutput,
    DetectionOutput,
    FP16InferenceError,
    HuggingFaceDetectionAdapter,
    TimmClassificationAdapter,
    TorchvisionClassificationAdapter,
    TorchvisionDetectionAdapter,
    UltralyticsDetectionAdapter,
    load_model,
)
from cvwb.models.registry import (
    REQUIRED_MODEL_FIELDS,
    VALID_COLOR_FORMATS,
    VALID_LIBRARIES,
    VALID_OUTPUT_SCHEMAS,
    VALID_TASKS,
    ModelRegistry,
    ModelSpec,
    get_model_spec,
    list_models,
    load_model_registry,
)

__all__ = [
    "BaseModelAdapter",
    "ClassificationOutput",
    "DetectionOutput",
    "FP16InferenceError",
    "HuggingFaceDetectionAdapter",
    "ModelRegistry",
    "ModelSpec",
    "REQUIRED_MODEL_FIELDS",
    "TimmClassificationAdapter",
    "TorchvisionClassificationAdapter",
    "TorchvisionDetectionAdapter",
    "UltralyticsDetectionAdapter",
    "VALID_COLOR_FORMATS",
    "VALID_LIBRARIES",
    "VALID_OUTPUT_SCHEMAS",
    "VALID_TASKS",
    "get_model_spec",
    "list_models",
    "load_model",
    "load_model_registry",
]
