# Robotics Perception Experiments (`experiments/`)

본 디렉터리는 기존 `donghyunLab` 워크벤치(`cvwb`, `tools/`, `datasets/`, `model_zoo/`) 위에서 로보틱스 인지(Robotics Perception) 시스템의 메모리·연산·지연·정확도 트레이드오프를 원리 단위부터 실측 검증하는 미니프로젝트 실험군을 관리한다.

> **구현 범위 안내**: 현재 실제로 구현·검증된 항목은 **`01_tensor_scope` / Experiment 01-01 (Tensor Layout & Copy Analysis)** 뿐이다. `02_detection_lab`부터 `07_edge_perception`까지는 후속 확장 계획 목록이며 아직 구현하지 않았다.

## 1. Mini-Project Roadmap

| 번호 | 디렉터리 | 주제 | 핵심 탐구 영역 | 상태 |
| --- | --- | --- | --- | --- |
| 01 | [01_tensor_scope/](01_tensor_scope/) | Tensor Layout, Memory & Copy Scope | Stride/Storage 기하, Zero-copy vs 암묵적 복사, NCHW vs Channels Last (`Exp 01-01`) | **구현 중 (`Exp 01-01`)** |
| 02 | `02_detection_lab/` | Real-Time 2D Object Detection Lab | 입력 해상도·NMS·후처리 병목 및 2-Stage/1-Stage/Transformer 지연 분해 | 계획됨 (미구현) |
| 03 | `03_segmentation_lab/` | Semantic & Instance Segmentation Lab | 마스크 디코더 메모리 대역폭, 업샘플링 비용, 비디오 분할(DAVIS 2017) | 계획됨 (미구현) |
| 04 | `04_tracking_lab/` | Multi-Object Tracking Lab | Detector-Tracker 결합 지연, Association 비용, MOT17 MOTA/IDF1/HOTA | 계획됨 (미구현) |
| 05 | `05_geometry_3d/` | 3D Geometry, Depth & 6D Pose Lab | 포인트 클라우드·메시(Open3D), BOP 6D Pose 파이프라인 및 좌표 정합 | 계획됨 (미구현) |
| 06 | `06_multimodal_fusion/` | Camera-LiDAR / Multi-Sensor Fusion | 동기화, 투영 오차, 다중 센서 특징 융합 지연 분석 | 계획됨 (미구현) |
| 07 | `07_edge_perception/` | Edge Deployment & TensorRT Lab | ONNX Graph 최적화, TensorRT FP16/INT8 캘리브레이션, Jetson Orin Nano 프로파일 검증 | 계획됨 (미구현) |

## 2. Shared Measurement & Reproducibility Standards

`experiments/` 하위의 모든 스크립트와 노트북은 다음 공통 계측 규약을 준수한다.

1. **부트스트랩 우선 호출**: `torch`, `torchvision`, `timm`, `ultralytics`, `transformers`, `fiftyone`, `tools.*`를 import하기 전에 반드시 `cvwb.env.bootstrap(create_dirs=True)`를 먼저 호출한다. 모든 데이터셋과 모델 가중치는 저장소 루트 기준 상대 경로(`./datasets`, `./model_zoo/weights`)에서 로드한다.
2. **환경 메타데이터 고정 기록**: 모든 실행은 `tools.benchmark.collect_environment_metadata()`로 Python, OS, PyTorch, Torchvision, CUDA 런타임, cuDNN, GPU 모델명, VRAM, TF32 설정을 `env_metadata.json`에 저장한다.
3. **워밍업 및 충분한 반복 계측**: GPU(예: `warmup_iters=20`, `measure_iters=100`)와 CPU(예: `warmup_iters=5`, `measure_iters=30`) 각각에 대해 워밍업과 본 측정 반복 횟수를 결과 표에 명시한다.
4. **GPU 커널 시간 vs End-to-End 지연 시간 분리**:
   - CUDA 실행에서는 CUDA Event(`start_evt.elapsed_time(end_evt)`)로 순수 GPU 연산 시간을 측정하고, `time.perf_counter()`로 커널 launch부터 `torch.cuda.synchronize()` 완료까지의 End-to-End 벽시계 시간을 별도로 기록한다.
   - CPU 실행에서는 두 지표 모두 `time.perf_counter()` 기준으로 기록한다.
5. **분포 통계 보고**: 단일 평균치에 의존하지 않고 **P50, P95, P99** 및 Mean을 함께 보고한다 (`p50 <= p95 <= p99` 불변식 검증).
6. **변환 비용과 연산 비용 분리**: 메모리 레이아웃 변환(`contiguous()`, `to(memory_format=torch.channels_last)`)을 포함하는 경우 **변환 단독 시간**, **사전 변환 후 순수 연산 시간(`compute_only`)**, **변환 포함 총 시간(`convert_plus_compute`)**을 분리 계측한다.
7. **수치 정합성 및 실패 사례 정직 보고**: 모든 최적화/레이아웃 변형은 기준 구성(NCHW FP32 등)과 `max_abs_diff`, `allclose`, 분류 `top1_match_rate`로 정합성을 검증한다. 기대한 가속이 나오지 않거나 오히려 느려지는 조건(소배치 `bs=1`, 변환 비용이 이득을 상쇄하는 경우, 에러·암묵적 복사 조건)도 과장 없이 실측 수치 그대로 기록한다.
8. **8 GB VRAM 메모리 위생 및 산출물 격리**:
   - 다중 모델·구성을 순차 비교할 때는 각 케이스 종료 후 `unload()` 및 `cleanup_model_memory()`로 GPU 메모리를 해제한다.
   - 모든 CSV, JSON, Agg PNG 그래프, 헤드리스 실행 노트북 사본은 Git 제외 경로인 `runs/experiments/<project>/<exp_id>/`에만 저장한다.
   - Git에 커밋하는 `.ipynb`는 출력(`outputs`)과 실행 횟수(`execution_count`)가 비어 있는 상태로 유지하며 푸시 전 `scripts/pre_push_check.py`를 통과해야 한다.
