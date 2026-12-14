# Review Log

마일스톤별 리뷰 의견과 채택/반영 내역을 기록한다.

## Pre-Implementation Architectural Review (Phase 0+1 착수 전)

- **Reviewer**: `opus-reviewer` (Board `#5`)
- **Decision**: 전 항목 채택 및 즉시 반영 (`coordinator`, Board `#6`)

| ID | Priority | 항목 | 결정 | 반영 내역 |
| --- | --- | --- | --- | --- |
| R0-1 | `[MUST]` | 모든 상대 경로를 CWD가 아닌 저장소 루트(`pyproject.toml` / `CVWB_ROOT`) 기준으로 해석 | 채택 | `src/cvwb/config.py`의 `find_repo_root()` 및 `_resolve_relative_or_abs()`로 구현하고 `tests/test_config_paths.py`에서 `notebooks/01_convolution` CWD 전환 테스트 검증 |
| R0-2 | `[MUST]` | ML 라이브러리 import 전 `cvwb.env.bootstrap()`으로 `TORCH_HOME`, `HF_HOME`, `HF_HUB_CACHE`, `TIMM_CACHE_DIR`, `YOLO_CONFIG_DIR`, `FIFTYONE_DATABASE_DIR`, `FIFTYONE_DATASET_ZOO_DIR` 지정 | 채택 | `src/cvwb/env.py`의 `bootstrap()` 및 `already_imported_ml_libs()` 구현, `scripts/check_env.py` 최상단에서 호출 |
| R0-3 | `[MUST]` | CUDA PyTorch/torchvision 선설치 후 `--upgrade-strategy only-if-needed`로 CPU 휠 덮어쓰기 방지, `pip check` 및 NumPy/Open3D/FiftyOne 호환성 확인, `check_env.py`에서 FiftyOne 지연 검사 | 채택 | `scripts/setup_env.ps1` 설치 순서 고정 및 CUDA 빌드 검증 추가, `scripts/check_env.py`에서 기본 실행 시 `importlib.metadata`/`find_spec` 기반 지연 검사 적용 |
| R0-4 | `[MUST]` | 공개 저장소 `.gitignore`에서 `datasets/*` + `!datasets/registry.yaml` + `!datasets/README.md` 패턴 사용 및 가중치/캐시/부분 다운로드 파일 차단 | 채택 | `.gitignore`에 `datasets/*` 및 `model_zoo/*` 부정 패턴과 `*.pt`, `yolo*.pt`, `*.part`, `.cvwb_manifest.json`, `runs/`, `.env`, `configs/paths.local.yaml`, `.ipynb_checkpoints/` 반영 |
| R0-5 | `[MUST]` | 데이터셋 체크섬 미제공 출처에 대한 임의 생성 금지(`checksum: null`), BOP Hugging Face 백엔드 및 재배포 제한 라이선스 명시 | 채택 | `datasets/registry.yaml` 및 `docs/DATASET_REGISTRY.md`에 반영 (`dataset-researcher`) |
| R0-6 | `[SHOULD]` | Windows DataLoader `spawn` 대응 (`num_workers: 4` 기본값, Dataset 클래스 `src/cvwb` 배치) 및 8 GB VRAM 메모리 관리 원칙 | 채택 | `configs/profiles/rtx3070_8gb.yaml` 기본값 반영 및 후속 Phase 2+ 구현 기준으로 유지 |

## Phase 1 Review (Dataset Registry & Documentation)

- **Reviewer**: `opus-reviewer` (Board `#9`)
- **Decision**: `#9.1`~`#9.8` 및 `#9.9` 일부 채택, `#9.9`의 `imagenette/320` 하위 디렉터리 변경안 기각 (`coordinator`, Board `#10`)

| ID | Priority | 항목 | 결정 | 반영 내역 / 사유 |
| --- | --- | --- | --- | --- |
| R1-1 | `[MUST]` | 모든 HTTP/HF 스플릿에 정확한 `size_bytes` 추가 | 채택 | `datasets/registry.yaml` 스플릿별 `size_bytes` 반영 (`dataset-researcher`) |
| R1-2 | `[MUST]` | 스플릿별 `extract_root` / `extract_to` (또는 `strip_prefix` / `extract_mode`) 명시 및 BOP 이중 중첩 방지 | 채택 | 실제 압축 내부 디렉터리 구조 확인 후 레지스트리 반영 (`dataset-researcher`) |
| R1-3 | `[MUST]` | `bop_ycbv` `train_real` 분할 압축 설명 수정, `multipart_group: train_real` 및 `extract_mode: manual_multipart` 추가 | 채택 | `.z01` 첫 번째 볼륨 / `.zip` 최종 중앙 디렉터리 볼륨 설명 정정 및 수동 병합 안내 추가 (`dataset-researcher`) |
| R1-4 | `[SHOULD]` | `FIFTYONE_DATASET_ZOO_DIR`를 `<data_root>/fiftyone_zoo`로 통일하고 Open Images는 명시적 `dataset_dir` 사용 | 채택 | `configs/paths.yaml` 및 `src/cvwb/config.py`에서 `FIFTYONE_DATASET_ZOO_DIR`를 `<data_root>/fiftyone_zoo`로 설정 (`infra`), `docs/DATASET_REGISTRY.md` §5.9 수정 (`dataset-researcher`) |
| R1-5 | `[SHOULD]` | DAVIS 2017 및 PASCAL VOC 공식 라이선스 문구 원문 기반 보수적 표기 | 채택 | 공식 페이지에서 미확인된 CC 라이선스 추정 제거 (`dataset-researcher`) |
| R1-6 | `[SHOULD]` | 백엔드별 스키마 필수 필드 명시 및 용량 단위 MiB 통일(`compressed_size_mib`, `uncompressed_size_mib`, `size_bytes`) | 채택 | YAML 스키마와 문서 표 단위 일관화 (`dataset-researcher`) |
| R1-7 | `[NIT]` | CLI 스플릿 예시(`annotations_trainval2017`), `lm_models` 설명 정정, 용어 다듬기 | 채택 | 문서 및 레지스트리 표현 정정 (`dataset-researcher`) |
| R1-8 | `[NIT]` | `imagenette_320`의 `storage_subdir`를 `imagenette/320`으로 변경 | 기각 | 설계 레이아웃이 `datasets/imagenette/`를 명시하며, 원본 아카이브 자체가 `imagenette2-320/`으로 압축 해제되어 추후 `imagenette2-160/`과 충돌 없이 공존 가능 |

## Phase 2 Review (Dataset Downloader & CLI)

- **Reviewer**: `opus-reviewer` (Board `#19`)
- **Decision**: 전 항목 채택 (`coordinator`, Board `#20`) 및 반영 완료 (`dataset-researcher`, Board `#21`)

| ID | Priority | 항목 | 결정 | 반영 내역 |
| --- | --- | --- | --- | --- |
| R2-1 | `[MUST]` | Hugging Face `hf_hub_download(..., local_dir=archive_path.parent)` 직접 저장으로 `HF_HUB_CACHE` 이중 디스크 점유 제거 | 채택 | `src/cvwb/datasets/downloader.py` `_download_huggingface_file()` 수정 및 단위 테스트 추가 |
| R2-2 | `[MUST]` | `.cvwb_manifest.json`에 `size_bytes`, `mtime_ns`, `verified: true` 저장으로 재실행 시 무해시 fast-path 적용 및 MD5+SHA-256 단일 패스 계산 | 채택 | `compute_file_hashes()` 단일 패스 및 pre-pass readiness 캐싱 반영, 재해시 0회 검증 테스트 추가 |
| R2-3 | `[MUST]` | 모든 HTTP 요청에 `Accept-Encoding: identity` 헤더 명시 | 채택 | `Range` 오프셋과 원시 서버 바이트 일치 보장 |
| R2-4 | `[SHOULD]` | 완료 크기와 일치하는 기존 `.part` 파일 삭제 전 무결성 검증 후 원자적 승격, FiftyOne 필터 시그니처 비교, URL별 재시도(2~3회) 후 미러 폴백, NTFS ADS(`:`)·예약 장치명 차단 | 채택 | `downloader.py` 반영 및 단위 테스트 추가 |
| R2-5 | `[NIT]` | 런타임 `assert`를 `DownloadError`로 교체, 수동 분할 압축 해제 명령어(`7z x ... -o...`) 명확화, `--priority` 하드코딩 용량 제거 | 채택 | `downloader.py` 및 `scripts/download_dataset.py` 반영 |

## Phase 0 Review (Bootstrap, Config, Lockfile & Public Repo Hygiene)

- **Reviewer**: `opus-reviewer` (Board `#24`)
- **Decision**: 전 항목 채택 (`coordinator`, Board `#25`)

| ID | Priority | 항목 | 결정 | 반영 내역 |
| --- | --- | --- | --- | --- |
| R0-7 | `[MUST]` | `TORCH_HOME`, `HF_HOME`, `HF_HUB_CACHE`, `TIMM_CACHE_DIR`를 `model_root` (`./model_zoo/weights/<backend>`) 하위로 통합하고 `cache_root` (`./runs/cache`)는 런타임 캐시/DB 전용으로 분리 | 채택 | `configs/paths.yaml`, `src/cvwb/config.py`, `tests/test_config_paths.py`, `README.md`, `docs/ENVIRONMENT_COMPATIBILITY.md` 갱신 |
| R0-8 | `[SHOULD]` | `bootstrap()` 호출 시 `already_imported_ml_libs()`가 비어 있지 않으면 `RuntimeWarning` 발생 | 채택 | `src/cvwb/env.py` 반영 및 단위 테스트 추가 |
| R0-9 | `[SHOULD]` | `requirements.lock.txt` 첫 줄에 `--extra-index-url https://download.pytorch.org/whl/cu126` 추가 및 UTF-8 (no BOM) 저장 | 채택 | `scripts/setup_env.ps1` 및 `requirements.lock.txt` 갱신 |
| R0-10 | `[SHOULD]` | `.gitignore`에 아카이브/바이너리/로그 안전망 추가 및 `scripts/pre_push_check.py` 구현 | 채택 | `.gitignore` 보강, `scripts/pre_push_check.py` 작성 (5 MiB 초과, 로컬 경로, 개인 이메일, 토큰, BOM, WIP/AI 주석, 노트북 미제거 출력 검사) |
| R0-11 | `[SHOULD]` | `find_repo_root()` 우선순위를 `CVWB_ROOT` -> 모듈 위치 -> CWD로 변경 | 채택 | `src/cvwb/config.py` 수정 및 `test_find_repo_root_prefers_cvwb_root_then_module_over_cwd` 추가 |
| R0-12 | `[NIT]` | `rtx3070_8gb.yaml` Windows 노트북 기본값 `num_workers: 2`, `persistent_workers: false`; `resolve_device("cuda")` 폴백 경고; `README.md`에 `bootstrap()` 선행 호출 문서화 | 채택 | 프로파일, `src/cvwb/env.py`, `README.md` 및 단위 테스트 반영 |

### Public Repository Notebook Policy (확정)

- Phase 6 실험 노트북은 검증 시 `runs/executed_notebooks/`로 헤드리스 실행하여 전체 셀 동작을 확인한다.
- 공개 GitHub 저장소에는 출력(base64 이미지, traceback, 로컬 경로)이 제거된 깨끗한 `.ipynb`만 커밋하며, `scripts/pre_push_check.py`가 푸시 전 미제거 노트북 출력을 자동 차단한다.

## Phase 4 Review (Pretrained Model Infrastructure)

- **Reviewer**: `opus-reviewer` (Board `#33`; Phase 0/1/2 리뷰 이후 5시간 외부 모델 할당량 제한으로 리뷰어 모델을 `claude-opus-5-5-medium` -> `gemini-4-neon-high`로 전환하여 수행)
- **Decision**: 전 항목(`#33.1`~`#33.6`) 채택 (`coordinator`, Board `#34`)

| ID | Priority | 항목 | 결정 | 반영 내역 |
| --- | --- | --- | --- | --- |
| R4-1 | `[MUST]` | `_ImageClassificationAdapter.preprocess`의 `F.interpolate((224, 224))` 강제 리사이즈를 종횡비 유지 단변 리사이즈 + CenterCrop(표준 ImageNet 평가 파이프라인)으로 교체 | 채택 | `src/cvwb/models/adapters.py` 반영 (`model-zoo`) |
| R4-2 | `[MUST]` | `_single_item_to_rgb_tensor`의 범위 추정 정규화 판별 제거, 명시적 `already_normalized: bool = False` 플래그 도입 및 이중 정규화 방지 테스트 추가 | 채택 | `adapters.py` 및 `tests/test_model_zoo.py` 반영 (`model-zoo`) |
| R4-3 | `[MUST]` | `_build_ultralytics_adapter`에서 임시 `model_root`(pytest `tmp_path` 등) 사용 시 `runs/cache/ultralytics/settings.json` 영구 덮어쓰기 방지 | 채택 | 기본 `model_root` 일치 시에만 `yolo_settings.update(...)` 수행 (`model-zoo`) |
| R4-4 | `[SHOULD]` | `_build_timm_adapter`에서 `pretrained=True`일 때 `spec.weights` 태그 명시 전달 | 채택 | 레지스트리 재현성 보장 (`model-zoo`) |
| R4-5 | `[SHOULD]` | `BaseModelAdapter.unload()`에서 `torch.cuda.synchronize()` 선행 호출 및 `reset_peak_stats: bool = True` 옵션 제공 | 채택 | 비동기 CUDA 커널 버퍼 해제 결정성 확보 (`model-zoo`) |
| R4-6 | `[NIT]` | `model_zoo/README.md`를 `README.md`·`datasets/README.md`와 동일한 한국어 기술 평서체(`~이다. ~하다.`)로 통일 | 채택 | `model_zoo/README.md` 갱신 (`model-zoo`) |

## Phase 3+5 Review (Visualization Toolchain, Dataset Browser & Inspector/Benchmark Tools)

- **Reviewer**: `opus-reviewer` (Board `#35`, `gemini-4-neon-high`)
- **Decision**: `#35.1`~`#35.7` 및 `#35.9` 채택, `#35.8` 보류 (`coordinator`, Board `#36`)

| ID | Priority | 항목 | 결정 | 반영 내역 / 사유 |
| --- | --- | --- | --- | --- |
| R35-1 | `[MUST]` | `LayerHookManager`에서 `nn.ReLU(inplace=True)` 등 in-place 모듈에 `register_full_backward_hook` 등록 생략(forward hook 유지) 및 `resnet18` backward 회귀 테스트 추가 | 채택 | `tools/feature_inspector/hooks.py` 및 `tests/test_visualizers.py` 반영 (`viz-tools`) |
| R35-2 | `[MUST]` | `detection_inspector._collect_tensor_maps` 중첩 `tuple`/`list`/`Mapping` 재귀 탐색으로 DETR `backbone` 및 Faster R-CNN `rpn.head` 빈 딕셔너리 버그 수정 | 채택 | `tools/feature_inspector/detection_inspector.py` 및 테스트 반영 (`viz-tools`) |
| R35-3 | `[MUST]` | `compute_detection_map`에서 `DetectionOutput` 직접 수용 및 정규화된 `label_names` 기반 클래스 매칭으로 YOLO(`0..79`) vs COCO GT(`1..90`) ID 불일치 해소 | 채택 | `tools/benchmark/runner.py` 및 단위 테스트 반영 (`viz-tools`) |
| R35-4 | `[MUST]` | `launch_netron`에 `wait: bool = False` 추가 및 `scripts/launch_tools.py netron`에서 `wait=True` 전달로 즉시 종료 버그 수정 | 채택 | `src/cvwb/viz/toolchain.py` 및 `scripts/launch_tools.py` 반영 (`viz-tools`) |
| R35-5 | `[SHOULD]` | `compute_theoretical_rf`에서 Squeeze-and-Excitation `AdaptiveAvgPool2d((1, 1))` 블록 무시 및 런타임 `assert` 제거 | 채택 | `tools/feature_inspector/receptive_field.py` 반영 (`viz-tools`) |
| R35-6 | `[SHOULD]` | `_capture_faster_rcnn_pre_nms` 디코딩 박스 `(th, tw)` 클리핑 후 원본 해상도 스케일링 | 채택 | `tools/feature_inspector/detection_inspector.py` 반영 (`viz-tools`) |
| R35-7 | `[SHOULD]` | `plot_benchmark_summary`에서 다중 `batch_size` 결과 키 충돌 방지 | 채택 | `tools/benchmark/report.py` 반영 (`viz-tools`) |
| R35-8 | `[NIT]` | `tools/dataset_browser/loader.py`의 `sample.save()`를 `dataset.set_values(...)` 배치 업데이트로 최적화 | 보류 | 현재 대화형 탐색 기준 500샘플 규모에서 충분한 성능을 보이며 구현 단순성 유지를 위해 후속 최적화로 보류 |
| R35-9 | `[NIT]` | `cvwb.env.bootstrap()` 내부에 `_BOOTSTRAPPED_ROOTS` 상태 추적 추가하여 사전 부트스트랩 이후 반복 호출 시 오경보(`RuntimeWarning`) 제거 | 채택 | `src/cvwb/env.py`, `src/cvwb/__init__.py`, `tests/test_config_paths.py` 반영 (`infra`) |

## Phase 6 Review (Learning Notebooks & Windows-Safe DataLoaders)

- **Reviewer**: `opus-reviewer` (Board `#43`, `gemini-4-neon-high`)
- **Decision**: `#43.1`~`#43.7` 채택, `#43.8` 현행 유지 (`coordinator`, Board `#44`)

| ID | Priority | 항목 | 결정 | 반영 내역 / 사유 |
| --- | --- | --- | --- | --- |
| R6-1 | `[MUST]` | NB01 Section 9의 `ResNet-50` `layer4` TRF 수치를 `483 px` -> `427 px`로 정정하여 실측 TRF 표와 일치화 | 채택 | `notebooks/01_convolution/01_conv_kernel_and_feature_maps.ipynb` 수정 (`notebooks`) |
| R6-2 | `[MUST]` | NB02 `DataLoader` 호출에서 `persistent_workers=cfg.profile.persistent_workers` 적용 (`False`, Windows `spawn` 워커 잔류 방지) | 채택 | `notebooks/02_cnn_training/01_cifar10_cnn_diagnostics.ipynb` 수정 (`notebooks`) |
| R6-3 | `[MUST]` | NB03·NB04 Section 8 요약 표에서 `fp32` 전용 정확도/mAP가 `fp16` 또는 `fp16_failed` 행에 중복 출력되지 않도록 `"-"` 표기 | 채택 | `03_backbone` 및 `04_detection` 노트북 수정 (`notebooks`) |
| R6-4 | `[SHOULD]` | `SmallDiagnosticCNN`을 모듈 최상위 클래스로 승격 및 `__all__` 노출 (직렬화·멀티프로세싱 호환) | 채택 | `src/cvwb/datasets/loaders.py` 수정 (`notebooks`) |
| R6-5 | `[SHOULD]` | NB01·NB02·NB03에서 `cleanup_model_memory()` 호출 전 전역 모델 참조 명시적 `del` 및 프로파일링 전 여분 모델 GPU 해제 | 채택 | NB01~NB03 메모리 해제 순서 보강 (`notebooks`) |
| R6-6 | `[SHOULD]` | NB04 `probe_loader`에 `num_workers=min(2, cfg.profile.num_workers)` 및 `persistent_workers=False` 적용하여 Windows `spawn` collate 실제 검증 | 채택 | NB04 Cell 6 수정 (`notebooks`) |
| R6-7 | `[SHOULD]` | Phase 7 헤드리스 실행 후 전 노트북 Section 9 서술과 실측 수치(NB02 실패 조건, NB04 FP16 결과 등) 재대조 | 채택 | Phase 7 실행 직후 검증 항목으로 반영 예정 |
| R6-8 | `[NIT]` | NB01의 `ImageToNormalizedTensor` 직접 리사이즈 vs NB03의 종횡비 유지 CenterCrop 차이 | 현행 유지 | NB01은 합성곱 산술/ERF 검증 목적의 고정 격자 입력 데모이므로 현행 유지 |

## Phase 7 Final Sign-Off (Execution Verification, Benchmarks & Public Push)

- **Reviewer**: `opus-reviewer` (Board `#69`, `gemini-4-neon-high`)
- **Decision**: **APPROVED FOR PUBLIC PUSH** (`0 [MUST]`, `0 [SHOULD]`; `coordinator`, Board `#70`)
- **Verified**: `docs/BENCHMARKS.md` 수치를 `runs/benchmarks/nb03_backbone_comparison.json`·`nb04_detection_comparison.json` 및 NB01~NB04 실측 로그와 교차 검증 완료, `tools/dataset_browser/loader.py` `_exact_sample_count()` 및 `docs/ENVIRONMENT_COMPATIBILITY.md` 확인, 전 문서·노트북 한국어 평서체(`~이다. ~하다.`)·빈 출력·위생 검사(`scripts/pre_push_check.py`) 통과.

## Experiment 01-01 Review (Tensor Layout & Copy Analysis)

- **Reviewer**: `opus-reviewer` (Board `#79`; `claude-opus-5-5-medium` 주간 외부 모델 할당량 소진으로 리뷰어 모델을 `gemini-4-neon-high`로 실행)
- **Decision**: `0 [MUST]`, `3 [SHOULD]` + `2 [NIT]` 전 항목 채택 (`coordinator`, Board `#80`) 및 반영 완료 (`notebooks` `#81`, `viz-tools` `#82`)

| ID | Priority | 항목 | 결정 | 반영 내역 |
| --- | --- | --- | --- | --- |
| R0101-1 | `[SHOULD]` | `REPORT_01_01.md` §4.2 CPU Conv2d 결합 행의 P95/P99 열 모호성 해소 | 채택 | CPU FP32 Conv2d 8개 행으로 분리하여 `part_c_op_benchmarks.csv`의 정확한 P50/P95/P99 명시 (`notebooks`) |
| R0101-2 | `[SHOULD]` | §4.2·§5에 3가지 시스템 해석 보강 (Ampere `tf32_cudnn_enabled=True` 10-bit mantissa drift, Part C 순수 `float16` vs Part D AMP `autocast` VRAM 차이, `mean` 기반 `FPS`와 `P50`/`P99` 꼬리 지연 관계) | 채택 | `experiments/01_tensor_scope/REPORT_01_01.md` §4.2·§5 보강 (`notebooks`) |
| R0101-3 | `[SHOULD]` | Part D 측정 루프 전 3종 GPU 입력 버퍼(`x_nchw`, `x_noncontig`, `x_nhwc`, `bs=32` 기준 약 `36.75 MB`) 사전 상주 사실을 리포트에 명시 | 채택 | `REPORT_01_01.md` §5에 절대 Peak VRAM 기준선 및 변형 간 상대 비교 해석 명시 (`notebooks`) |
| R0101-4 | `[NIT]` | `verify_strided_offset_formula` 랜덤 좌표 샘플링에서 첫 중복 시 `break` 대신 제한된 재시도 상한(`max_attempts`) 적용 | 채택 | `experiments/01_tensor_scope/exp_01_01_layout_copy.py` 수정 (`viz-tools`) |
| R0101-5 | `[NIT]` | `_preprocess_pil_imagenet_batch` 내 미사용 `import torch.nn.functional as F` 제거 | 채택 | `experiments/01_tensor_scope/exp_01_01_layout_copy.py` 정리 (`viz-tools`) |
