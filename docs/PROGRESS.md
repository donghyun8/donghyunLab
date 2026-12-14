# Project Progress

`donghyunLab` CV & Neural Network Workbench의 단계별 구축 현황을 추적한다.

## Milestone Overview

| Phase | Scope | Status | Verification |
| --- | --- | --- | --- |
| Phase 0 | 프로젝트 부트스트랩, 상대 경로/프로파일 설정, Python 3.11.9 `.venv`, Git/GitHub 공개 저장소 | Completed | `check_env.py --require-cuda --import-fiftyone` PASS, `pytest tests/test_config_paths.py` 9/9 PASS, `pre_push_check.py` PASS, Opus 리뷰 `#24`·`#35.9` 반영 완료 |
| Phase 1 | 공식 데이터셋 리서치, `datasets/registry.yaml` v1.1, `datasets/README.md`, `docs/DATASET_REGISTRY.md` | Completed | 12개 엔트리 / 38개 스플릿 검증, Opus 리뷰 `#9` 반영 완료 |
| Phase 2 | 데이터셋 다운로더(`src/cvwb/datasets/`), CLI(`scripts/download_dataset.py`), 우선 데이터셋 확보 | In Progress | `pytest tests/test_dataset_registry.py` 11/11 PASS, Opus 리뷰 `#19` 반영 완료, `--priority` 다운로드 진행 중 |
| Phase 3 | 시각화 툴체인(`src/cvwb/viz/`), FiftyOne 데이터셋 브라우저(`tools/dataset_browser/`), 실행 스크립트 | Completed | `pytest tests/test_visualizers.py` 포함 18/18 PASS, Opus 리뷰 `#35` 반영 완료 |
| Phase 4 | 사전학습 모델 레지스트리(`model_zoo/`), 4개 백엔드 통합 어댑터(`src/cvwb/models/`), 모델 프리페치 | Completed | `pytest tests/test_model_zoo.py -m "not slow"` 14/14 PASS, RTX 3070 7/7 프리페치 및 스모크 PASS, Opus 리뷰 `#33` 반영 완료 |
| Phase 5 | 커스텀 특징맵/커널/ERF/CAM/탐지/증강 인스펙터 및 순차 벤치마크 도구(`tools/`) | Completed | `pytest tests/test_visualizers.py tests/test_benchmark.py` 18/18 PASS, Opus 리뷰 `#35` 반영 완료 |
| Phase 6 | 학습 실험 노트북 01~04, `src/cvwb/datasets/loaders.py`, 로드맵 README 05~08 | In Progress | 4개 노트북 작성·AST/어조/위생 검증 완료, Opus 리뷰 `#43` 반영 진행 중 |
| Phase 7 | 전체 테스트, 헤드리스 노트북 실행 검증(`runs/executed_notebooks/`), 최종 문서화 및 공개 저장소 푸시 | Pending | 우선 데이터셋 완료 후 진행 예정 |

## Completed & Verified Phase Summaries

### Phase 0 — Bootstrap, Config & Environment (`infra`)

- 저장소 루트 기준 상대 경로(`CVWB_ROOT` -> 모듈 위치 -> CWD) 및 가중치/캐시 분리 구조 확정:
  - `model_root` (`./model_zoo/weights`): `TORCH_HOME`, `HF_HOME`, `HF_HUB_CACHE`, `TIMM_CACHE_DIR`, `FIFTYONE_MODEL_ZOO_DIR`, Ultralytics 가중치
  - `data_root` (`./datasets`): `FIFTYONE_DATASET_ZOO_DIR` (`./datasets/fiftyone_zoo`)
  - `cache_root` (`./runs/cache`): `YOLO_CONFIG_DIR`, `FIFTYONE_DATABASE_DIR`, `MPLCONFIGDIR`
- `.venv` (Python `3.11.9`, `torch 2.14.1+cu126`, `torchvision 0.29.1+cu126`, `open3d 0.20.0`, `fiftyone 1.22.1`, `numpy 2.4.6`, `pip check` 통과), IPython 커널 `donghyunlab` 등록, `requirements.lock.txt` (`--extra-index-url` 포함, UTF-8 without BOM), `scripts/pre_push_check.py`.
- `tests/test_config_paths.py`: **9/9 PASS**. 로컬 Git 초기화 및 공개 원격 저장소 `https://github.com/donghyun8/donghyunLab` 연결 완료 (미푸시 유지).

### Phase 1 & 2 — Dataset Registry & Downloader (`dataset-researcher`)

- `datasets/registry.yaml` (`schema_version: "1.1"`): 12개 데이터셋 / 38개 스플릿, 실측 `size_bytes`, 압축 내부 구조 기반 `extract_mode`/`extract_to`/`strip_prefix`/`extract_root`, `bop_ycbv` 분할 압축 메타데이터, 검증된 공식 체크섬 및 라이선스 명시.
- `src/cvwb/datasets/{registry,downloader}.py`, `scripts/download_dataset.py`: HTTP 206/200 안전한 재개(`Accept-Encoding: identity`), `hf_hub_download(..., local_dir=...)` 단일 사본 저장, `.cvwb_manifest.json` stat fast-path 중복 방지, 경로 순회/NTFS ADS 차단.
- `tests/test_dataset_registry.py`: **11/11 PASS**. 우선 데이터셋 5개 스플릿(`1,668.6 MiB`) 다운로드 진행 중.

### Phase 3 & 5 — Visualization Toolchain & Custom Inspectors / Benchmark (`viz-tools`)

- `src/cvwb/viz/toolchain.py`, `tools/dataset_browser/`, `scripts/launch_{browser,tools}.py`: TensorBoard, Netron (`wait=True` CLI 지원), PyTorch Profiler -> Perfetto (`wait=1, warmup=1, active=3`), Open3D 3-view 투영, FiftyOne 로컬 데이터셋·다중 모델 예측 브라우저.
- `tools/feature_inspector/{hooks,kernels,receptive_field,cam,detection_inspector}.py`, `tools/augmentation_inspector/inspector.py`, `tools/benchmark/{runner,report}.py`:
  - in-place ReLU 안전 `LayerHookManager`, SE 블록 제외 TRF/ERF, batch=1 VRAM 안전 Grad-CAM & ViT Attention Rollout, Faster R-CNN/YOLO/DETR Backbone·Neck·Head 및 Pre/Post-NMS 비교, Albumentations 박스·마스크 정합성 검사, 순차 VRAM 정리 및 `label_names` 정규화 기반 COCO mAP/FP32·FP16 벤치마크 러너.
- `tests/test_visualizers.py` + `tests/test_benchmark.py`: **18/18 PASS**.

### Phase 4 — Pretrained Model Infrastructure (`model-zoo`)

- `model_zoo/registry.yaml`, `model_zoo/README.md`, `src/cvwb/models/{registry,adapters}.py`, `scripts/prefetch_model.py`:
  - 9개 모델 등록 (`torchvision`, `timm`, `ultralytics`, `huggingface`), 종횡비 유지 ImageNet 평가 전처리(`crop_pct`), 명시적 `already_normalized` 플래그, Ultralytics CWD 누수 및 `settings.json` 오염 방지, `FP16InferenceError` 명시 보고, `unload()` CUDA 동기화 및 메모리 정리.
- `tests/test_model_zoo.py -m "not slow"`: **14/14 PASS**.
- RTX 3070 7종 프리페치·추론 스모크 **7/7 PASS** (`resnet18`, `resnet50`, `mobilenet_v3_large`, `vit_base_patch16_224`, `yolo11n`, `fasterrcnn_resnet50_fpn_v2`, `detr_resnet50`; `model_zoo/weights/` 총 `825.65 MiB`, 루트 `*.pt` 누수 0건).

### Phase 6 — Learning Notebooks & Spawn-Safe Loaders (`notebooks`)

- `src/cvwb/datasets/loaders.py`: Windows `spawn` 안전 로컬 CIFAR-10/100, Imagenette 320, COCO 2017 Val 로더 및 `SmallDiagnosticCNN` 학습/평가기.
- 핵심 노트북 4종(`01_convolution`, `02_cnn_training`, `03_backbone`, `04_detection`, 필수 9개 섹션, `~이다. ~하다.` 평서체, 1차 논문 인용, `donghyunlab` 커널, 빈 출력 유지) 및 후속 로드맵 README 4종(`05_segmentation`~`08_tensorrt`).
- AST·어조·위생 검증 완료 및 Opus 리뷰 `#43` 수정 반영 중.
