# Project Progress

`donghyunLab` CV & Neural Network Workbench의 단계별 구축 및 검증 완료 현황을 기록한다.

## Milestone Overview

| Phase | Scope | Status | Verification |
| --- | --- | --- | --- |
| Phase 0 | 프로젝트 부트스트랩, 상대 경로/프로파일 설정, Python 3.11.9 `.venv`, Git/GitHub 공개 저장소 | Completed | `check_env.py --require-cuda --import-fiftyone` PASS, `pytest tests/test_config_paths.py` 9/9 PASS, Opus 리뷰 `#24`·`#35.9` 반영 |
| Phase 1 | 공식 데이터셋 리서치, `datasets/registry.yaml` v1.1, `datasets/README.md`, `docs/DATASET_REGISTRY.md` | Completed | 12개 엔트리 / 38개 스플릿 검증, Opus 리뷰 `#9` 반영 |
| Phase 2 | 데이터셋 다운로더(`src/cvwb/datasets/`), CLI(`scripts/download_dataset.py`), 우선 데이터셋 확보 | Completed | `pytest tests/test_dataset_registry.py` 11/11 PASS, 우선 5개 스플릿 다운로드·검증·압축 해제·fast-path dedup(`516.8 ms`) PASS, Opus 리뷰 `#19` 반영 |
| Phase 3 | 시각화 툴체인(`src/cvwb/viz/`), FiftyOne 데이터셋 브라우저(`tools/dataset_browser/`), 실행 스크립트 | Completed | `pytest tests/test_visualizers.py` PASS, FiftyOne CIFAR-10/Imagenette/COCO 2017 Val 등록·중복 방지·`yolo11n` 예측 부착·Open3D/CLI 실검증 PASS, Opus 리뷰 `#35` 반영 |
| Phase 4 | 사전학습 모델 레지스트리(`model_zoo/`), 4개 백엔드 통합 어댑터(`src/cvwb/models/`), 모델 프리페치 | Completed | `pytest tests/test_model_zoo.py -m "not slow"` 14/14 PASS, RTX 3070 7/7 프리페치(`825.65 MiB`)·추론 스모크 PASS, Opus 리뷰 `#33` 반영 |
| Phase 5 | 커스텀 특징맵/커널/ERF/CAM/탐지/증강 인스펙터 및 순차 벤치마크 도구(`tools/`) | Completed | `pytest tests/test_visualizers.py tests/test_benchmark.py` 18/18 PASS, Opus 리뷰 `#35` 반영 |
| Phase 6 | 학습 실험 노트북 01~04, `src/cvwb/datasets/loaders.py`, 로드맵 README 05~08 | Completed | 4개 노트북 작성·AST/어조/위생 검증 및 Opus 리뷰 `#43` 반영 완료 |
| Phase 7 | 통합 테스트, RTX 3070 헤드리스 노트북 4종 전수 실행, 벤치마크/호환성 문서화, 공개 저장소 푸시 | Completed | `pytest tests -m "not slow"` 52/52 PASS, NB01~NB04 헤드리스 실행 0 오류, `docs/BENCHMARKS.md` 작성, `pre_push_check.py` PASS |

## Verified Artifacts & Measurements

### Phase 0 — Bootstrap, Config & Environment (`infra`)

- 저장소 루트 기준 상대 경로(`CVWB_ROOT` -> 설치된 `cvwb` 모듈 위치 -> CWD) 및 가중치/데이터/런타임 캐시 분리:
  - `model_root` (`./model_zoo/weights`): `TORCH_HOME`, `HF_HOME`, `HF_HUB_CACHE`, `TIMM_CACHE_DIR`, `FIFTYONE_MODEL_ZOO_DIR`, Ultralytics 가중치
  - `data_root` (`./datasets`): `FIFTYONE_DATASET_ZOO_DIR` (`./datasets/fiftyone_zoo`)
  - `cache_root` (`./runs/cache`): `YOLO_CONFIG_DIR`, `FIFTYONE_DATABASE_DIR`, `MPLCONFIGDIR`
- `.venv`: Python `3.11.9`, `torch 2.14.1+cu126`, `torchvision 0.29.1+cu126`, `open3d 0.20.0`, `fiftyone 1.22.1`, `numpy 2.4.6` (`pip check` 통과), IPython 커널 `donghyunlab` 등록, `requirements.lock.txt` (`--extra-index-url` 포함, UTF-8 without BOM), `scripts/pre_push_check.py`.
- 공개 GitHub 저장소 `https://github.com/donghyun8/donghyunLab` (`main` 브랜치, 초기 커밋 `2d697ae` 푸시 완료).

### Phase 1 & 2 — Dataset Registry & Priority Acquisition (`dataset-researcher`)

- `datasets/registry.yaml` (`schema_version: "1.1"`): 12개 데이터셋 / 38개 스플릿, 실측 `size_bytes`, 추출 메타데이터(`extract_mode`/`extract_to`/`strip_prefix`/`extract_root`), `bop_ycbv` 분할 압축 메타데이터, 공식 체크섬 및 라이선스 명시.
- 우선 데이터셋 5개 스플릿 확보 완료 (`scripts/download_dataset.py --priority --yes`):
  - 압축 합계: **1,749,656,103 B (`1,668.6 MiB`)** / 디스크 총 점유(원본 아카이브 보존 + 압축 해제): **3,929.9 MiB (~3.84 GiB)**
  - `cifar10` (`50,000 train` + `10,000 test`, MD5 검증, `340.2 MiB`), `cifar100` (`50,000 train` + `10,000 test`, MD5 검증, `338.8 MiB`), `imagenette_320` (`9,469 train` + `3,925 val`, `659.2 MiB`), `coco2017` (`val2017` `5,000`장 + `instances_val2017.json` `36,781`개 어노테이션, `2,591.7 MiB`).
  - 재실행 fast-path 중복 방지: 5/5 스플릿 `516.8 ms` 만에 매니페스트 stat 캐시 스킵(재다운로드·재해시 0회), `cifar10 --verify-only` 통과.
  - `git status`: `datasets/` 하위 미추적 원본 데이터·아카이브·매니페스트 0건.

### Phase 3 & 5 — Visualization Toolchain, FiftyOne Browser & Inspectors (`viz-tools`)

- FiftyOne 실측 검증 (`runs/cache/fiftyone/db` 격리, 사용자 홈 `.fiftyone` 미생성):
  - `cvwb_cifar10_test` (`100` 샘플), `cvwb_imagenette_val` (`100` 샘플), `cvwb_coco2017_val` (`50` 샘플, `ground_truth` `365`박스 + `pred_yolo11n` `10`샘플 `64`박스 부착) 등록 및 재실행 중복 방지 통과.
  - Windows FiftyOne 1.22.1 WiredTiger `estimated_document_count()` 초기화 대응(`dataset.count("id")`) 반영.
- Open3D `0.20.0` 헤드리스 스모크 통과, `scripts/launch_tools.py` (`tensorboard`, `netron`, `jupyter`, `perfetto` — NB02 실 트레이스 자동 탐지) 검증 완료.
- `tests/test_visualizers.py` + `tests/test_benchmark.py`: **18/18 PASS**.

### Phase 4 — Pretrained Model Infrastructure (`model-zoo`)

- 9개 모델 레지스트리 및 4개 백엔드(`torchvision`, `timm`, `ultralytics`, `huggingface`) 통합 어댑터 구현.
- RTX 3070 7종 프리페치 및 추론 스모크 **7/7 PASS** (`model_zoo/weights/` 총 **825.65 MiB**, Git 제외, 루트 `*.pt` 누수 0건).
- `tests/test_model_zoo.py -m "not slow"`: **14/14 PASS**.

### Phase 6 & 7 — Executed Notebooks & Benchmarks (`notebooks`, `infra`)

- RTX 3070 헤드리스 실행(`runs/executed_notebooks/`) 4/4 전수 **0 오류** 통과 (Git 추적 `.ipynb`는 출력 제거 상태 유지):
  - `NB01` (`01_conv_kernel_and_feature_maps.ipynb`): `22s`, PNG `6장`, ONNX `44.58 MB`, ResNet-18/50 TRF vs ERF 실측.
  - `NB02` (`01_cifar10_cnn_diagnostics.ipynb`): `4m 41s`, PNG `6장`, Condition A `63.30%` / B `57.50%` (+15.81% 과적합 격차) / C `10.00%` (Dead-ReLU `90.3%`), TensorBoard + Perfetto 트레이스 생성.
  - `NB03` (`01_resnet_mobilenet_vit_comparison.ipynb`): `37s`, PNG `7장`, ViT-B/16 `90.0%` (`10.09 ms`) vs ResNet-50 `85.0%` (`12.78 ms`) vs MobileNetV3-Large `76.0%` (`44.9 MB` VRAM).
  - `NB04` (`01_coco_detection_pipeline_analysis.ipynb`): PNG `10장`, Faster R-CNN `57.2%` mAP (FP16 `1.50x` 가속) vs DETR `47.1%` vs YOLO11n `45.6%` (`74.4 FPS`, `46.3 MB` VRAM), Pre/Post-NMS 및 Albumentations BBox 정합성 실측.
- 상세 수치는 `docs/BENCHMARKS.md`에 기록하였다.

## Known Limitations & Next Expansion Roadmap

- **현재 환경 제약**:
  - Windows `spawn` 멀티프로세싱 특성상 노트북 `DataLoader`는 `num_workers=2`, `persistent_workers=False`가 안전하다.
  - PyTorch Eager `batch=1` 추론에서는 `autocast(float16)` 캐스팅 오버헤드로 소형/단일 배치 모델의 지연 시간이 오히려 증가할 수 있으므로(NB03·NB04 실측), 실전 배포 속도 검증은 대배치 또는 ONNX Runtime / TensorRT 정적 엔진으로 수행해야 한다.
  - `bop_ycbv`의 `train_real` 분할 아카이브(`.z01` + `.zip`)는 Python 표준 `zipfile`이 미지원하므로 `7-Zip` 또는 `zip -s 0` 수동 병합이 필요하다.
- **확장 로드맵**:
  - `notebooks/05_segmentation/` — DAVIS 2017 / COCO 기반 Semantic·Instance·Video Object Segmentation 실험
  - `notebooks/06_tracking/` — MOT17 기반 Multi-Object Tracking (ByteTrack / BoT-SORT, MOTA/IDF1/HOTA)
  - `notebooks/07_transformer/` — ViT / DETR / DINOv2 어텐션·멀티스케일 표현 및 BOP 6D Pose(Open3D 연계) 실험
  - `notebooks/08_tensorrt/` — ONNX Runtime / TensorRT FP16·INT8 캘리브레이션 및 Jetson Orin Nano(`configs/profiles/jetson_orin_nano.yaml`) 배포 벤치마크
  - 멀티 하드웨어 프로파일 확장 검증: `configs/profiles/{rtx4070_laptop,colab,jetson_orin_nano}.yaml` 실기 비교 추가.
