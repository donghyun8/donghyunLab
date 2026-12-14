# RTX 3070 8GB Benchmarks & Experimental Results

로컬 Windows + NVIDIA GeForce RTX 3070 (8 GB VRAM) 환경에서 4개 핵심 실험 노트북(`NB01`~`NB04`)을 헤드리스로 끝까지 실행하여 실측한 결과를 정리한다. 모든 원시 리포트(`JSON`/`CSV`)와 실행 산출물(`runs/executed_notebooks/`, `runs/notebook_figures/`, `runs/benchmarks/`)은 `.gitignore` 대상인 `runs/` 아래에 저장된다.

## 1. Measurement Environment

- **GPU**: NVIDIA GeForce RTX 3070 (`8,191 MiB` VRAM, Ampere SM `8.6`)
- **Driver / CUDA**: NVIDIA Driver `610.88` (CUDA UMD `13.3`) / PyTorch CUDA `12.6` (`cuDNN 91002`)
- **Runtime**: Python `3.11.9`, `torch 2.14.1+cu126`, `torchvision 0.29.1+cu126`, `timm 1.0.32`, `ultralytics 8.4.238`, `transformers 5.27.1`
- **Profile**: `configs/profiles/rtx3070_8gb.yaml` (`num_workers=2`, `persistent_workers=False`, 순차 모델 로드 + `unload()` + `torch.cuda.synchronize()` + `empty_cache()`)

## 2. NB01 — Convolution Arithmetic & TRF vs ERF

대상 노트북: `notebooks/01_convolution/01_conv_kernel_and_feature_maps.ipynb` (실행 시간 `22s`, 오류 `0건`, 시각화 PNG `6장`, ONNX 추출 `runs/netron/resnet18_nb01.onnx` `44.58 MB`, opset `17`).

- 2D 합성곱 산술 검증 6종(`kernel`/`stride`/`padding`/`dilation`)은 이론 출력 공간 크기(`224x224`, `222x222`, `112x112`)와 전 항목 일치하였다.
- 입력 해상도 `224x224`, 샘플 수 `ERF_SAMPLES=8` 기준 `ResNet-18`과 `ResNet-50`의 이론 수용 영역(TRF) 대비 실효 수용 영역(ERF, Luo et al. NeurIPS 2016) 실측 결과는 다음과 같다.

| Model | Stage | TRF (px) | ERF `r20` (px) | ERF `r50` (px) | ERF `r95` (px) | `Area(>5%)` |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `resnet18` | `layer2` | 99 | 7.3 | 13.6 | 30.8 | 4.05% |
| `resnet18` | `layer3` | 211 | 18.0 | 32.9 | 68.1 | 21.56% |
| `resnet18` | `layer4` | 435 | 46.6 | 78.4 | 145.3 | 99.31% |
| `resnet50` | `layer2` | 91 | 5.7 | 11.4 | 27.2 | 2.61% |
| `resnet50` | `layer3` | 267 | 18.8 | 36.2 | 85.0 | 20.14% |
| `resnet50` | `layer4` | 427 | 31.8 | 57.4 | 117.1 | 31.86% |

- 두 아키텍처 모두 중간 스테이지(`layer2`, `layer3`)에서 실효 수용 영역(`r95`)이 이론 수용 영역보다 현저히 좁은 가우시안 중심 집중 분포를 보인다. `layer4`에서 `ResNet-18`은 BasicBlock(블록당 3x3 합성곱 2회) 구조로 인해 `ResNet-50` Bottleneck(블록당 3x3 합성곱 1회)보다 TRF(`435 px` vs `427 px`)와 ERF 확산 면적(`99.31%` vs `31.86%`)이 모두 더 넓게 측정되었다.

## 3. NB02 — CIFAR-10 CNN Training Diagnostics & Profiler

대상 노트북: `notebooks/02_cnn_training/01_cifar10_cnn_diagnostics.ipynb` (실행 시간 `4m 41s`, 오류 `0건`, 시각화 PNG `6장`).

- **실험 조건**: `SmallDiagnosticCNN` (`570,794` 파라미터), CIFAR-10 (`train=20,000`, `val=4,000`), `5 epochs`, `batch_size=128`, `num_workers=2`, `persistent_workers=False`.

| Condition | Setup | Best Val Acc | Final Train Acc | Final Val Acc | Overfit Gap (Tr-Va) | Mean Grad L2 | Dead-ReLU Ratio | Diverged |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| A: Baseline | `BN=True`, `Augment=True`, `AdamW lr=1e-3` | **63.30%** | 67.00% | 62.72% | +4.27% | 2.803 | 49.1% | `False` |
| B: No-Aug | `BN=True`, `Augment=False`, `AdamW lr=1e-3` | 57.50% | 71.91% | 56.10% | +15.81% | 2.859 | 48.4% | `False` |
| C: Failure | `BN=False`, `Augment=False`, `AdamW lr=5e-2` | 10.00% | 10.21% | 10.00% | +0.21% | 0.086 | **90.3%** | `False` |

- 데이터 증강 제거(Condition B)는 일반화 격차를 `+4.27%`에서 `+15.81%`로 `+11.54%p` 확대시켰다.
- BatchNorm 제거 + 과도한 학습률 `lr=5e-2`(Condition C)에서는 Dead-ReLU 비율이 `90.3%`로 급등하고 평균 그래디언트 L2 노름이 `0.086`으로 붕괴하면서 검증 정확도가 무작위 수준(`10.00%`)에 고착되는 전형적인 Dying ReLU 실패 현상이 재현되었다.

### PyTorch Profiler Summary (`cuda:0`)

- 스케줄: `schedule(wait=1, warmup=1, active=3)`, 총 Self CUDA 시간 `91.79 ms`, Perfetto 트레이스 `runs/profiler/nb02_small_cnn/nb02_small_cnn.pt.trace.json` (`382.1 KB`), TensorBoard 로그 `runs/tensorboard/nb02_cifar10_cnn/comparison_run/` (`1,653.9 KB`).

| Operator | Self CUDA Share | Self CUDA Time |
| --- | ---: | ---: |
| `aten::cudnn_convolution` | 38.48% | 35.32 ms |
| `aten::max_pool2d_with_indices` | 23.04% | 21.15 ms |
| `aten::cudnn_batch_norm` | 22.12% | 20.31 ms |
| `aten::clamp_min` (ReLU) | 15.77% | 14.47 ms |

## 4. NB03 — ImageNet Classification Backbone Comparison

대상 노트북: `notebooks/03_backbone/01_resnet_mobilenet_vit_comparison.ipynb` (실행 시간 `37s`, 오류 `0건`, 시각화 PNG `7장`, 리포트 `runs/benchmarks/nb03_backbone_comparison.{json,csv}`).

- **실험 조건**: Imagenette 320 Val (`N=100`, ImageNet-1K synset 인덱스 기준, 종횡비 유지 단변 리사이즈 + CenterCrop), RTX 3070 `batch=1`, `warmup=10`, `measure=30`.

| Model | Params | Precision | Status | Top-1 (FP32) | Top-5 (FP32) | Mean (ms) | p50 (ms) | p95 (ms) | FPS | Peak VRAM (MB) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `resnet50` | 25.56M | FP32 | `ok` | 85.0% | 99.0% | 12.78 | 12.70 | 13.72 | 78.3 | 127.6 |
| `resnet50` | 25.56M | FP16 | `ok` | - | - | 15.54 | 15.33 | 16.94 | 64.4 | 167.2 |
| `mobilenet_v3_large` | 5.48M | FP32 | `ok` | 76.0% | 97.0% | 15.05 | 15.65 | 17.50 | 66.5 | **44.9** |
| `mobilenet_v3_large` | 5.48M | FP16 | `ok` | - | - | 16.21 | 16.23 | 17.71 | 61.7 | 48.4 |
| `vit_base_patch16_224` | 86.57M | FP32 | `ok` | **90.0%** | **100.0%** | **10.09** | **9.84** | **12.04** | **99.1** | 354.6 |
| `vit_base_patch16_224` | 86.57M | FP16 | `ok` | - | - | 14.75 | 14.53 | 16.63 | 67.8 | 528.5 |

- `mobilenet_v3_large`는 Peak VRAM이 `44.9 MB`로 `vit_base_patch16_224`(`354.6 MB`) 대비 약 8배 적으나, 데스크톱 GPU의 `batch=1` PyTorch Eager 실행에서는 다수의 소규모 depthwise-separable 커널 런치 오버헤드로 인해 대형 융합 GEMM/SDPA 커널을 활용하는 ViT-B/16(`10.09 ms`)보다 지연 시간이 더 길게 측정되었다.
- `batch=1` Eager 모드에서는 `torch.amp.autocast("cuda", dtype=torch.float16)`의 동적 타입 캐스팅·디스패치 비용이 연산량 절감분을 상회하여 3개 분류 백본 모두 FP16 지연 시간이 FP32보다 소폭 증가하였다. 이는 대배치 추론이나 정적 그래프 최적화(TensorRT / `torch.compile`)와 구분해야 하는 핵심 실측 특성이다.

## 5. NB04 — COCO 2017 Val Object Detection Pipeline Comparison

대상 노트북: `notebooks/04_detection/01_coco_detection_pipeline_analysis.ipynb` (오류 `0건`, 시각화 PNG `10장`, 리포트 `runs/benchmarks/nb04_detection_comparison.{json,csv}`).

- **실험 조건**: COCO 2017 Val (`N=40`), 정규화된 `label_names` 기준 101-point COCO mAP 평가, RTX 3070 `batch=1`, `warmup=5`, `measure=15`.

| Model | Params | Precision | Status | mAP (FP32) | AP50 (FP32) | AP75 (FP32) | Mean (ms) | p50 (ms) | p95 (ms) | FPS | Peak VRAM (MB) |
| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `fasterrcnn_resnet50_fpn_v2` | 43.71M | FP32 | `ok` | **57.2%** | **77.1%** | **62.6%** | 80.09 | 79.70 | 82.47 | 12.5 | 628.9 |
| `fasterrcnn_resnet50_fpn_v2` | 43.71M | FP16 | `ok` (`fp16_verified=False` 경고) | - | - | - | 53.27 | 53.10 | 54.78 | 18.8 | 587.1 |
| `yolo11n` | 2.62M | FP32 | `ok` | 45.6% | 58.9% | 50.3% | **13.44** | **13.36** | **15.11** | **74.4** | **46.3** |
| `yolo11n` | 2.62M | FP16 | `ok` | - | - | - | 18.95 | 18.24 | 22.82 | 52.8 | 42.1 |
| `detr_resnet50` | 41.52M | FP32 | `ok` | 47.1% | 64.9% | 50.2% | 60.01 | 59.82 | 61.37 | 16.7 | 439.0 |
| `detr_resnet50` | 41.52M | FP16 | `ok` (`fp16_verified=False` 경고) | - | - | - | 64.21 | 63.43 | 67.65 | 15.6 | 410.1 |

- **연산량 대비 FP16 효과**: 고해상도 2-stage 탐지기인 `fasterrcnn_resnet50_fpn_v2`는 연산 비중이 커서 `batch=1`에서도 FP16 적용 시 `80.09 ms -> 53.27 ms`(**1.50x 가속**)로 뚜렷한 속도 향상을 보였다. 반면 경량 모델(`yolo11n`)과 소배치 Transformer(`detr_resnet50`)는 동적 `autocast` 오버헤드로 인해 `batch=1`에서 FP32가 더 빨랐다. `fasterrcnn_resnet50_fpn_v2`와 `detr_resnet50`은 수치 안정성 검증 전까지 레지스트리에서 `fp16_verified: false` 경고를 유지한다.

### Pre-NMS vs Post-NMS Candidate Suppression (`coco_id=1268`, 11 GT boxes, `score>=0.25`, `IoU=0.50`)

| Model | Pre-NMS Candidates | Post-NMS Final Boxes | Suppression / Filtering Rate | Mechanism |
| --- | ---: | ---: | ---: | --- |
| `fasterrcnn_resnet50_fpn_v2` | 293 | 15 | 94.9% | RPN + RoIHead class-wise NMS |
| `yolo11n` | 106 | 7 | 93.4% | Anchor-free dense head + NMS |
| `detr_resnet50` | 45 | 13 | 71.1% | NMS-free Hungarian set prediction (score threshold filtering) |

### Albumentations Synchronized BBox Consistency (`5` samples × `11` GT boxes = `55` original boxes)

- 유지 `30`개, 소실(`dropped`) `25`개(`drop_rate=45.45%`), 경계 절단(`clipped`) `5`개(`clip_rate=16.67%`), 평균 면적 비율(`mean_area_ratio`) `1.9598`.
