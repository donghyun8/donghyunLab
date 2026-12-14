# 학습 실험 노트북 (`notebooks/`)

본 디렉터리는 컴퓨터 비전(CV)과 신경망(Neural Network)의 핵심 원리를 이론, 실행 코드, 내부 표현 시각화, 정량 지표, 실패 조건까지 하나의 재현 가능한 단위로 정리한 실험 노트북 모음이다. 모든 노트북은 프로젝트 루트 기준 상대 경로(`cvwb.env.bootstrap(create_dirs=True)`)와 Windows `spawn` 안전 데이터 로더(`cvwb.datasets.loaders`)를 사용하여 RTX 3070 8 GB VRAM 또는 CPU 폴백 환경에서 독립적으로 실행되도록 설계한다.

## 공통 구조 (9단계 표준 템플릿)

각 실험 노트북은 다음 9개 절을 동일한 순서로 포함한다.

1. `1. 실험 목적`
2. `2. 관련 이론` (핵심 수식 및 1차 학술 논문·공식 문서 인용)
3. `3. 데이터셋` (로컬 경로, 분할, 전처리 규약)
4. `4. 모델` (아키텍처, 가중치 출처, 파라미터 규모)
5. `5. 통제 변수` (시드, 장치, 정밀도, 배치 크기, 입력 해상도, `num_workers`)
6. `6. 실행 코드` (`bootstrap(create_dirs=True)` 우선 호출 및 `cvwb`/`tools` 재사용)
7. `7. 시각화` (`<runs_root>/notebook_figures/<nb_name>/` 저장 및 인라인 출력)
8. `8. 평가 지표` (정확도, mAP, 지연 시간, FPS, Peak VRAM 등 정량 표)
9. `9. 결과 해석 및 실패 조건` (정량·정성 해석과 명시적 실패 재현 조건)

## 커리큘럼 및 노트북 목록

| 단계 | 경로 | 주제 | 데이터셋 | 주요 모델 | 상태 |
|---|---|---|---|---|---|
| 01 | [01_conv_kernel_and_feature_maps.ipynb](01_convolution/01_conv_kernel_and_feature_maps.ipynb) | 2D 합성곱 산술, 커널/특징맵, TRF vs ERF, ONNX/Netron | Imagenette 320 | ResNet-18, ResNet-50 | 구현 완료 |
| 02 | [01_cifar10_cnn_diagnostics.ipynb](02_cnn_training/01_cifar10_cnn_diagnostics.ipynb) | CNN 학습 루프, Hook 활성화/기울기 진단, 증강, Profiler, 실패 실험 | CIFAR-10 | SmallDiagnosticCNN (BN 유/무) | 구현 완료 |
| 03 | [01_resnet_mobilenet_vit_comparison.ipynb](03_backbone/01_resnet_mobilenet_vit_comparison.ipynb) | ResNet-50 vs MobileNetV3-Large vs ViT-B/16 비교, Grad-CAM/Attention, FP32/FP16 벤치마크 | Imagenette 320 | ResNet-50, MobileNetV3-Large, ViT-B/16 | 구현 완료 |
| 04 | [01_coco_detection_pipeline_analysis.ipynb](04_detection/01_coco_detection_pipeline_analysis.ipynb) | 2-Stage/1-Stage/Transformer 탐지기 파이프라인, FPN, Pre/Post-NMS, BBox 증강, COCO mAP | MS COCO 2017 Val | Faster R-CNN v2, YOLO11n, DETR ResNet-50 | 구현 완료 |
| 05 | [05_segmentation/README.md](05_segmentation/README.md) | 의미론적·인스턴스·비디오 분할 | PASCAL VOC, COCO, DAVIS 2017 | DeepLabV3+, Mask R-CNN, SAM 계열 | 확장 예정 |
| 06 | [06_tracking/README.md](06_tracking/README.md) | 다중 객체 추적(MOT) 및 6D 자세 추정 연계 | MOT17, BOP (`bop_lm`, `bop_ycbv`, `bop_tless`) | ByteTrack, BoT-SORT, FoundationPose 계열 | 확장 예정 |
| 07 | [07_transformer/README.md](07_transformer/README.md) | 계층형 비전 트랜스포머 및 자기지도 사전학습 | Imagenette 320, COCO 2017 | Swin, DINOv2, Deformable DETR | 확장 예정 |
| 08 | [08_tensorrt/README.md](08_tensorrt/README.md) | ONNX 최적화, TensorRT FP16/INT8 양자화, Jetson Orin Nano 배포 | Imagenette 320, COCO 2017 | ResNet-50, MobileNetV3, YOLO11n | 확장 예정 |

## 연계 심화 실험 (`experiments/`)

- [experiments/01_tensor_scope/](../experiments/01_tensor_scope/) — **Experiment 01-01: Tensor Layout & Copy Analysis**. NB01(합성곱 산술·커널·TRF/ERF)의 메모리 시스템 확장편으로, PyTorch Tensor의 논리 Shape과 물리 Storage/Stride 차이, Zero-copy vs 암묵적 복사, NCHW vs Channels Last 연산·`ResNet-18` 추론 지연(GPU Event vs End-to-End P50/P95/P99)을 실측 분석한다. 전체 로드맵 및 공통 계측 규약은 [experiments/README.md](../experiments/README.md)에 정리되어 있다.

## 실행 전 준비 및 규약

- Jupyter 커널은 `Python 3.11 (donghyunLab)` (`donghyunlab`)을 사용한다.
- 모든 노트북의 첫 코드 셀은 `torch`, `timm`, `ultralytics`, `transformers`, `fiftyone` 등을 불러오기 전에 반드시 `from cvwb.env import bootstrap; cfg = bootstrap(create_dirs=True)`를 호출한다.
- Git 저장소에는 셀 출력(`outputs`)과 실행 횟수(`execution_count`)가 비어 있는 깨끗한 `.ipynb`만 커밋한다. 헤드리스 실행 산출물은 `<runs_root>/executed_notebooks/`와 `<runs_root>/notebook_figures/`에 저장한다.
- RTX 3070 8 GB VRAM 환경에서 다중 모델 비교 노트북(03, 04)은 한 번에 하나의 모델만 GPU에 적재하고 `adapter.unload()` 및 `cleanup_model_memory()`로 메모리를 해제한 뒤 다음 모델을 적재한다.
