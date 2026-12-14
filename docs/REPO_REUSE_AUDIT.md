# Repository Reuse Audit — Experiment 01-01

본 문서는 Robotics Perception 실험 로드맵의 첫 번째 단위인 **Experiment 01-01 (Tensor Layout & Copy Analysis)** 구현에 앞서 기존 `donghyunLab` 저장소(커밋 `e8b0d6c` 기준)의 구조, 모듈, 데이터셋, 캐시된 모델, 테스트 및 위생 정책을 실사한 결과와 재사용 매핑을 기록한다.

## 1. Existing Repository Inventory

| 영역 | 주요 경로 및 구성 요소 | 현재 검증 상태 |
| --- | --- | --- |
| **설정·환경 부트스트랩** | `src/cvwb/{config,env}.py`, `configs/paths.yaml`, `configs/profiles/{rtx3070_8gb,cpu,rtx4070_laptop,colab,jetson_orin_nano}.yaml` | `bootstrap(create_dirs=True)`로 저장소 루트(`CVWB_ROOT` -> 모듈 -> CWD) 기준 상대 경로를 해석하고 가중치(`model_root`)·데이터(`data_root`)·런타임 캐시(`cache_root`) 환경 변수를 격리한다. `resolve_device()`는 CUDA 미지원 시 경고와 함께 CPU로 폴백한다. |
| **데이터셋 레지스트리 및 로컬 로더** | `datasets/registry.yaml` (`schema_version: "1.1"`), `src/cvwb/datasets/{registry,downloader,loaders}.py`, `scripts/download_dataset.py` | 12개 데이터셋/38개 스플릿이 등록되어 있으며, 우선 5개 스플릿(`cifar10`, `cifar100`, `imagenette_320`, `coco2017` `val2017` + `annotations_trainval2017`, `1,668.6 MiB` 압축 / `3,929.9 MiB` 디스크 점유)이 로컬 추출 완료되어 있다. 특히 `datasets/imagenette/imagenette2-320/val/`에 `3,925`장의 실제 RGB 이미지가 존재하며, `LocalImagenetteDataset`, `seed_everything`, `IMAGENET_MEAN`/`IMAGENET_STD`가 Windows `spawn` 안전 형태로 구현되어 있다. |
| **모델 레지스트리 및 로컬 가중치** | `model_zoo/registry.yaml`, `src/cvwb/models/{registry,adapters}.py`, `scripts/prefetch_model.py` | 4개 백엔드(`torchvision`, `timm`, `ultralytics`, `huggingface`) 9개 모델이 등록되어 있으며 핵심 7종(`825.65 MiB`)이 `model_zoo/weights/`에 로컬 캐시되어 있다. `resnet18` 가중치(`model_zoo/weights/torch/checkpoints/resnet18-f37072fd.pth`)는 재다운로드 없이 즉시 로드 가능하며, `load_model("resnet18", ...)`가 종횡비 보존 전처리, CUDA/CPU 전환, FP16 autocast, `unload()`를 제공한다. |
| **시각화 및 진단 도구** | `src/cvwb/viz/toolchain.py`, `tools/{dataset_browser,feature_inspector,augmentation_inspector,benchmark}/` | TensorBoard, Netron, PyTorch Profiler(Perfetto), Open3D, FiftyOne 브라우저, Hook/Kernel/TRF/ERF/Grad-CAM/ViT Attention/Detection Pre-Post NMS/Albumentations 인스펙터와 `SequentialBenchmarkRunner`가 구현되어 있다. 모든 그래프는 `FigureCanvasAgg` 기반 헤드리스 안전 방식으로 `runs/` 아래에 저장된다. |
| **학습 실험 노트북** | `notebooks/01_convolution`..`04_detection` (`*.ipynb`), `notebooks/05_segmentation`..`08_tensorrt` (`README.md`) | NB01~NB04 4종이 RTX 3070 헤드리스 실행(`0` 오류) 검증 완료되었다. NB01은 2D 합성곱 산술, 필터/특징맵, TRF vs ERF, ONNX 내보내기에 초점을 두며, Tensor의 물리 Storage/Stride/Copy/Channels Last 메모리 레이아웃 분석과는 주제가 중복되지 않는다. |
| **테스트 및 공개 저장소 위생** | `tests/test_{config_paths,dataset_registry,model_zoo,visualizers,benchmark}.py`, `.gitignore`, `scripts/pre_push_check.py` | `pytest tests -m "not slow"` **52/52 PASS**. `.gitignore`가 `.venv/`, `runs/`, 원본 데이터셋(`datasets/*` 부정 패턴), 모델 가중치(`model_zoo/weights/`, `*.pt`, `*.pth`, `*.onnx` 등)를 엄격히 차단하며, `scripts/pre_push_check.py`가 5 MiB 초과 파일, 로컬 경로, 개인 이메일, 토큰, BOM, WIP/AI 주석, 미제거 노트북 출력을 자동 검사한다. |
| **하드웨어 및 런타임** | `.venv` (`Python 3.11.9`), `requirements.lock.txt`, `docs/ENVIRONMENT_COMPATIBILITY.md` | Windows 64-bit, NVIDIA GeForce RTX 3070 (`8,191 MiB` VRAM, Ampere SM `8.6`), Driver `610.88` (CUDA UMD `13.3`), `torch 2.14.1+cu126`, `torchvision 0.29.1+cu126`, `cuDNN 91002`, `numpy 2.4.6`. 신규 외부 패키지 설치 없이 즉시 실험 가능하다. |

## 2. Experiment 01-01 Reuse & Minimal Extension Mapping

불필요한 저장소 재구성이나 추상화 없이 기존 컴포넌트를 그대로 재사용하고, 공통 계측 기준에 필수적인 최소 기능만 하위 호환 방식으로 확장한다.

| 대상 모듈 / 자산 | 처리 방식 | Experiment 01-01 활용 및 변경 범위 |
| --- | --- | --- |
| `src/cvwb/{config,env}.py`, `configs/profiles/{rtx3070_8gb,cpu}.yaml` | **100% 직접 재사용** | 스크립트·노트북 최상단에서 `cvwb.env.bootstrap(create_dirs=True)` 호출 후 `torch` 및 `tools.*`를 import하여 상대 경로·캐시 격리·장치 폴백을 그대로 따른다. |
| `src/cvwb/datasets/loaders.py` (`LocalImagenetteDataset`, `seed_everything`) | **100% 직접 재사용** | Part B(실제 RGB 파이프라인 추적), Part C(stem `Conv2d`), Part D(`ResNet-18` 추론)에서 `datasets/imagenette/imagenette2-320/val` 실제 이미지를 로드한다. |
| `src/cvwb/models/adapters.py` (`load_model("resnet18", ...)`) | **100% 직접 재사용** | Part D에서 로컬 캐시된 사전학습 `ResNet-18` 가중치(`.nn_module`, 전처리, `unload()`)를 재사용하여 NCHW vs Channels Last 추론을 비교한다. |
| `tools/benchmark/{runner,report,__init__}.py`, `tests/test_benchmark.py` | **하위 호환 최소 확장** | 1) `measure_latency_and_vram()`에 `latency_p99_ms`, `warmup_iters`, `measure_iters` 및 CUDA 실행 시 GPU 커널 시간(CUDA Event)과 동기화 End-to-End 벽시계 시간(`time.perf_counter()`, `e2e_mean/p50/p95/p99_ms`) 분리 계측 추가.<br>2) `BenchmarkRecord` 및 `report.py` `CSV_COLUMNS`에 `latency_p99_ms`, `e2e_*_ms`, `memory_format` 선택 필드(`None` 기본값) 추가.<br>3) `collect_environment_metadata(device="auto")` 헬퍼 추가 및 export. 기존 52개 테스트와 호출 시그니처는 100% 유지된다. |
| `experiments/01_tensor_scope/` | **신규 추가** | `exp_01_01_layout_copy.py`(Part A~D 모듈·CLI), `01_01_tensor_layout_and_copy.ipynb`(출력 제거 클린 노트북), `README.md`, `REPORT_01_01.md`를 응집 배치한다. |
| `tests/test_exp_01_01_tensor_layout.py` | **신규 추가** | Strided 오프셋 공식, Storage 공유·복사 판별, 비연속 `view` `RuntimeError`, `expand` stride=0 동작, 경량 CPU 스모크(수치 정합성·`p50 <= p95 <= p99`·CSV/PNG 산출) 단위 테스트를 추가한다. |
| `runs/experiments/01_tensor_scope/exp_01_01/` | **기존 `.gitignore` 정책 준수** | 모든 측정 CSV, `env_metadata.json`, Agg PNG 그래프, 헤드리스 실행 완료 노트북 사본은 Git 제외 경로인 `runs/` 아래에만 저장한다. |
| 의존성 (`pyproject.toml`, `requirements.lock.txt`) | **변경 없음** | 신규 서드파티 패키지 추가 0건으로 기존 `.venv`를 그대로 사용한다. |
