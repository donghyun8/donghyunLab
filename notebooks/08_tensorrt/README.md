# 08. ONNX Optimization & TensorRT Deployment (`notebooks/08_tensorrt/`)

본 디렉터리는 학습·검증된 PyTorch 컴퓨터 비전 모델을 프로덕션 및 엣지 추론 엔진(ONNX Runtime, NVIDIA TensorRT)으로 변환하고, 정밀도 축소(FP16, INT8 PTQ)에 따른 정확도-지연시간-메모리 트레이드오프를 검증하는 확장 영역이다.

## 예정 실험 주제

1. **ONNX Export 및 그래프 정합성 검증**: `cvwb.viz.toolchain.export_onnx_for_netron()`으로 opset 17 그래프를 추출하고 Netron으로 연산자 융합(Conv+BN+ReLU folding) 및 동적 축(dynamic batch/shape)을 점검한다.
2. **FP32 vs FP16 vs INT8 PTQ 정밀도-지연시간 분석**: TensorRT 빌더 및 엔트로피/MinMax 보정(calibration)을 적용하여 분류(ResNet-50, MobileNetV3-Large)와 탐지(YOLO11n) 모델의 정확도 저하($\Delta\text{Top-1}$, $\Delta\text{mAP}$)와 처리량 향상을 측정한다.
3. **수치 불안정 및 연산자 폴백 실패 조건 분석**: LayerNorm, Softmax, RoIAlign, 비표준 NMS 후처리에서 발생하는 TensorRT 변환 실패, FP16 오버플로(NaN/Inf), 보정 데이터 분포 불일치로 인한 INT8 정확도 급락 사례를 기록한다.

## 대상 데이터셋 (`datasets/registry.yaml`)

- `imagenette_320`: 분류 백본의 ONNX/TensorRT 출력 오차(max abs diff, cosine similarity) 및 INT8 보정 세트 구성에 사용한다.
- `coco2017`: 객체 탐지기 변환 전후 `mAP@0.5:0.95` 유지 여부와 End-to-End(전처리 + 추론 + NMS) 지연 시간 계측에 사용한다.

## 하드웨어 타깃 (`configs/profiles/`)

- **1차 검증 환경 (`rtx3070_8gb`)**: 데스크톱 RTX 3070 (Ampere SM 8.6, 8 GB 전용 VRAM, Windows)에서 `onnx_opset: 17` 기준 PyTorch Eager, ONNX Runtime CUDA, TensorRT 엔진 성능을 비교한다.
- **2차 엣지 타깃 (`jetson_orin_nano`)**: NVIDIA Jetson Orin Nano (Ampere SM 8.7, 8 GB 통합 메모리, ARM64, `tensorrt_preferred: true`)에서 전력 프로파일(7W / 15W)별 안정 FPS, 열 스로틀링, 통합 메모리 점유 한계를 계측한다.
