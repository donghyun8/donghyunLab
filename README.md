# donghyunLab — CV & Neural Network Workbench

Computer Vision 및 딥러닝 아키텍처의 내부 원리 검증, 데이터셋 파이프라인, 모델 벤치마크, 배포 실험을 위한 연구 워크벤치이다.

## Directory Layout

- `configs/` — 상대 경로 기본 설정(`paths.yaml`) 및 하드웨어 프로파일(`configs/profiles/*.yaml`)
- `src/cvwb/` — 공통 설정, 환경 부트스트랩, 데이터셋/모델/시각화 코어 패키지
- `datasets/` — 공식 데이터셋 레지스트리(`registry.yaml`) 및 로컬 데이터 저장소 (원본 데이터는 Git 제외)
- `model_zoo/` — 모델 레지스트리 및 로컬 가중치 캐시 (`model_zoo/weights/`는 Git 제외)
- `notebooks/` — 주제별 실험 노트북 (`01_convolution` ~ `08_tensorrt`)
- `tools/` — 데이터셋 브라우저, 특징맵/증강 인스펙터, 벤치마크 도구
- `scripts/` — 가상환경 구성(`setup_env.ps1`), 환경 진단(`check_env.py`), 푸시 전 위생 검사(`pre_push_check.py`)
- `runs/` — 학습 로그, 프로파일링 결과, 런타임 캐시 (Git 제외)
- `docs/` — 진행 기록, 리뷰 로그, 환경 호환성 및 데이터셋 문서
- `tests/` — 설정/경로/핵심 유틸리티 단위 테스트

## Path & Cache Management

모든 기본 경로는 저장소 루트(`CVWB_ROOT` -> 설치된 `cvwb` 모듈 위치 -> CWD 순으로 탐색) 대비 상대 경로로 해석된다.

- `./datasets` (`CVWB_DATA_ROOT`) — 원본 데이터셋 및 FiftyOne Zoo 데이터셋(`FIFTYONE_DATASET_ZOO_DIR=./datasets/fiftyone_zoo`)
- `./model_zoo/weights` (`CVWB_MODEL_ROOT`) — 모델 가중치 캐시(`TORCH_HOME`, `HF_HOME`, `HF_HUB_CACHE`, `TIMM_CACHE_DIR`, `FIFTYONE_MODEL_ZOO_DIR`, Ultralytics 가중치)
- `./runs` (`CVWB_RUNS_ROOT`) — 학습 로그, 벤치마크 리포트, 프로파일러 트레이스, 헤드리스 노트북 실행 산출물
- `./runs/cache` (`CVWB_CACHE_ROOT`) — 런타임 설정/DB 캐시(`YOLO_CONFIG_DIR`, `FIFTYONE_DATABASE_DIR`, `MPLCONFIGDIR`)

로컬 전용 경로 재정의가 필요하면 Git에서 제외된 `configs/paths.local.yaml`을 생성하거나 위 환경 변수를 설정한다.

### Bootstrap Ordering (Notebooks & Scripts)

`torch`, `transformers`, `timm`, `ultralytics`, `fiftyone` 또는 `tools.*`를 import하기 전에 반드시 `cvwb.env.bootstrap()`을 먼저 호출해야 한다.

```python
from cvwb.env import bootstrap

cfg = bootstrap()
# 이후 torch, timm, transformers, ultralytics, fiftyone, tools.* import
```

`bootstrap()`은 위 환경 변수를 설정하고 저장소 루트를 `sys.path`에 추가하여 `notebooks/0x_*/` 하위에서도 `import tools.*`가 동작하도록 보장한다. ML 라이브러리가 이미 import된 뒤 호출되면 `RuntimeWarning`을 발생시킨다.

## Quickstart (Windows PowerShell)

```powershell
# 1. 가상환경 생성 및 의존성 설치
.\scripts\setup_env.ps1

# 2. 환경 및 CUDA 검증
.\.venv\Scripts\python.exe .\scripts\check_env.py --require-cuda

# 3. 단위 테스트 실행
.\.venv\Scripts\pytest.exe

# 4. 공개 저장소 푸시 전 위생 검사
.\.venv\Scripts\python.exe .\scripts\pre_push_check.py
```

## Public Repository & Data Policy

이 저장소는 공개 저장소로 운영되며, 원본 데이터셋, 모델 가중치(`*.pt`, `*.pth`, `*.onnx`, `*.safetensors`, `*.bin`), 압축 아카이브, 가상환경(`.venv`), 실행 아티팩트(`runs/`), 로컬 경로 오버라이드(`configs/paths.local.yaml`)는 커밋하지 않는다. 노트북은 `runs/executed_notebooks/`로 헤드리스 실행 검증 후 출력이 제거된 깨끗한 상태로 커밋한다. 모든 데이터셋은 각 공식 출처 및 라이선스 조건에 따라 로컬에서 직접 내려받아 사용한다.
