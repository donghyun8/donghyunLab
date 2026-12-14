# Environment Compatibility Report

로컬 Windows + NVIDIA RTX 3070 환경에서 실측한 Python 3.11.9 가상환경(`.venv`) 패키지 버전, CUDA 검증 결과, 라이브러리 간 호환성 메모를 기록한다.

## 1. Hardware & Driver Baseline

- **OS**: Windows (64-bit, `win32`)
- **Python**: `3.11.9` (`.venv`)
- **GPU**: NVIDIA GeForce RTX 3070 (`8,191 MiB` VRAM, Ampere SM `8.6`)
- **NVIDIA Driver**: `610.88` (CUDA UMD `13.3`)
- **PyTorch CUDA Build**: `2.14.1+cu126` (CUDA `12.6`, cuDNN `91002`)
- **BF16 Support**: `True` (`torch.cuda.is_bf16_supported()`)
- **CUDA Smoke Test**: FP16 `256x256` `torch.matmul` on `cuda:0` — **PASS**

## 2. Measured Core Package Versions

`scripts/setup_env.ps1 -CudaIndex cu126` 실행 및 `scripts/check_env.py --require-cuda --import-fiftyone` 실측 결과이다. (`pip check`: `No broken requirements found.`)

| Package | Import Name | Measured Version | Status |
| --- | --- | --- | --- |
| PyTorch | `torch` | `2.14.1+cu126` | OK (CUDA active) |
| Torchvision | `torchvision` | `0.29.1+cu126` | OK (CUDA active) |
| timm | `timm` | `1.0.32` | OK |
| Ultralytics | `ultralytics` | `8.4.238` | OK |
| Transformers | `transformers` | `5.27.1` | OK |
| Albumentations | `albumentations` | `2.0.8` | OK |
| FiftyOne | `fiftyone` | `1.22.1` | OK (lazy metadata + config import) |
| Open3D | `open3d` | `0.20.0` | OK |
| TensorBoard | `tensorboard` | `2.22.0` | OK |
| Netron | `netron` | `9.4.0` | OK |
| JupyterLab | `jupyterlab` | `4.6.7` | OK |
| IPython Kernel | `ipykernel` | `7.4.0` | OK (`donghyunlab` registered) |
| NumPy | `numpy` | `2.4.6` | OK |
| OpenCV | `cv2` | `5.1.0.95` | OK |
| Pillow | `PIL` | `13.0.0` | OK |
| ONNX | `onnx` | `1.23.2` | OK |
| scikit-learn | `sklearn` | `1.9.1` | OK |
| Matplotlib | `matplotlib` | `3.11.2` | OK |
| Seaborn | `seaborn` | `0.13.2` | OK |
| PyYAML | `yaml` | `6.0.4` | OK |
| Requests | `requests` | `2.34.2` | OK |
| tqdm | `tqdm` | `4.70.1` | OK |
| pytest | `pytest` | `9.2.0` | OK |

전체 고정 버전 목록은 저장소 루트의 `requirements.lock.txt`에 저장되어 있다 (`pip freeze --exclude-editable`).

## 3. Compatibility & Operational Notes

### 3.1 PyTorch CUDA Wheel Protection

- `torch`와 `torchvision`을 반드시 PyTorch CUDA 인덱스(`https://download.pytorch.org/whl/cu126`)에서 먼저 설치한 뒤, 나머지 패키지를 `--upgrade-strategy only-if-needed`로 설치해야 한다.
- 이 순서를 지키지 않으면 `ultralytics` 또는 `timm` 설치 과정에서 PyPI CPU 전용 `torch` 휠이 기존 CUDA 빌드를 덮어쓸 수 있다. `scripts/setup_env.ps1`는 설치 후 `torch.version.cuda`가 `None`이 아닌지 자동 검증한다.

### 3.2 NumPy 2.x / Open3D / FiftyOne Compatibility

- `open3d 0.20.0`, `fiftyone 1.22.1`, `ultralytics 8.4.238`, `albumentations 2.0.8`, `torch 2.14.1+cu126` 조합은 `numpy 2.4.6` 환경에서 충돌 없이 공존한다 (`pip check` 통과).
- 과거 Open3D `0.18.x` 이하에서 발생하던 `numpy<2` 강제 제약은 Open3D `0.20.0`에서 해소되었다.

### 3.3 FiftyOne Database & Zoo Cache Binding

- `fiftyone`은 최상위 모듈 import 시 로컬 MongoDB(`mongod`) 프로세스 기동을 시도할 수 있다. 따라서 `scripts/check_env.py` 기본 실행에서는 `importlib.metadata`와 `find_spec`으로 지연 검사하고, `--import-fiftyone` 옵션 사용 시 `fiftyone.core.config.load_config()`로 경로 바인딩만 검증한다.
- 모든 스크립트와 노트북은 ML 라이브러리 및 `tools.*` import 전에 `cvwb.env.bootstrap(create_dirs=True)`를 호출하여 가중치와 런타임 캐시 경로를 분리 고정해야 한다.
  - **모델 가중치 (`model_root = ./model_zoo/weights`)**: `TORCH_HOME`, `HF_HOME`, `HF_HUB_CACHE`, `TIMM_CACHE_DIR`, `FIFTYONE_MODEL_ZOO_DIR`, Ultralytics 가중치 (`./model_zoo/weights/<backend>`)
  - **데이터셋 (`data_root = ./datasets`)**: `FIFTYONE_DATASET_ZOO_DIR` (`./datasets/fiftyone_zoo`)
  - **런타임 캐시 (`cache_root = ./runs/cache`)**: `FIFTYONE_DATABASE_DIR` (`./runs/cache/fiftyone/db`), `YOLO_CONFIG_DIR` (`./runs/cache/ultralytics`), `MPLCONFIGDIR` (`./runs/cache/matplotlib`)
  - 이 분리 구조 덕분에 `runs/`를 정리해도 대용량 사전학습 가중치가 삭제되지 않는다.

### 3.4 Windows Multiprocessing & 8 GB VRAM Constraints

- Windows PyTorch `DataLoader`는 `spawn` 방식을 사용하므로, `Dataset` 클래스와 `collate_fn`은 노트북 셀 내부가 아니라 `src/cvwb/` 모듈에 정의하고 스크립트 진입점은 `if __name__ == "__main__":`으로 보호한다.
- RTX 3070 8 GB 환경(`configs/profiles/rtx3070_8gb.yaml`)은 Windows 노트북 재실행 안전성을 위해 `num_workers: 2`, `persistent_workers: false`, `amp: true` (`float16`), 모델 전환 시 `del` + `gc.collect()` + `torch.cuda.empty_cache()`를 기본 운용 기준으로 사용한다.

### 3.5 Windows FiftyOne WiredTiger `estimated_document_count()` Quirk

- 실측 검증 과정에서 Windows 환경의 FiftyOne `1.22.1` + `fiftyone-db 1.4.1` 조합에서 `mongod`가 종료 후 재기동될 때 `len(dataset)` / `dataset.count()`가 내부적으로 호출하는 MongoDB `estimated_document_count()`가 `0`으로 초기화되는 현상을 확인하였다 (실제 샘플 문서는 `count_documents({})` 기준으로 정상 보존됨).
- `tools/dataset_browser/loader.py`는 `_exact_sample_count(dataset)` 헬퍼(`dataset.count("id")`)를 사용하여 재실행 시에도 정확한 샘플 수와 중복 등록 방지를 보장한다 (`cvwb_cifar10_test`, `cvwb_imagenette_val`, `cvwb_coco2017_val` 실측 통과).
- 모든 FiftyOne WiredTiger 데이터 파일은 `runs/cache/fiftyone/db`에만 생성되며, 사용자 홈 디렉터리의 기본 `.fiftyone` 경로는 생성되지 않음을 확인하였다.

### 3.6 RTX 3070 `batch=1` PyTorch Eager `autocast(float16)` Observations

- NB03(분류 백본 3종) 및 NB04(객체 탐지기 3종)의 RTX 3070 `batch=1` PyTorch Eager 벤치마크에서 다음 특성이 실측되었다.
  - 연산 비중이 큰 2-stage 고해상도 탐지기(`fasterrcnn_resnet50_fpn_v2`)는 `batch=1`에서도 `autocast(float16)` 적용 시 `80.09 ms -> 53.27 ms`(**1.50x 가속**)를 달성하였다.
  - 반면 `resnet50`, `mobilenet_v3_large`, `vit_base_patch16_224`, `yolo11n`, `detr_resnet50`은 `batch=1` Eager 실행에서 동적 `autocast` 캐스팅·디스패치 오버헤드가 Tensor Core 연산 절감분을 상회하여 FP32가 더 낮은 지연 시간을 기록하였다.
  - 따라서 `batch=1` 실시간 저지연 최적화는 동적 `autocast` 대신 ONNX Runtime / TensorRT FP16 정적 엔진 변환(`notebooks/08_tensorrt/`) 또는 대배치(`batch>=16`) FP16 추론으로 검증하는 것이 타당하다.
