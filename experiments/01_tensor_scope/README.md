# 01. Tensor Scope — Experiment 01-01: 텐서 메모리 레이아웃 및 암묵적 복사 분석

본 디렉터리는 PyTorch 텐서의 내부 저장소(storage), 스트라이드(stride), 오프셋(storage offset), 암묵적/명시적 복사(copy), 그리고 `NCHW` 대 `Channels Last (NHWC)` 메모리 레이아웃이 개별 연산자와 사전학습 `ResNet-18` 추론 지연 시간에 미치는 영향을 실증적으로 측정하는 첫 번째 시스템 실험(`Experiment 01-01`)을 포함한다.

## 실험 목적

1. Strided 메모리 주소 공식 $\text{byte\_offset} = (\text{storage\_offset} + \sum_k i_k \cdot \text{stride}_k) \times \text{element\_size}$와 무복사(zero-copy) 뷰 연산 대 암묵적·명시적 복사 연산의 경계를 검증한다.
2. 실제 Imagenette 320 RGB 이미지가 `PIL → NumPy(HWC) → torch.from_numpy → permute(2,0,1) → contiguous() / channels_last` 파이프라인을 통과할 때 발생하는 메모리 공유와 복사 지점을 추적한다.
3. GPU(CUDA Event 커널 시간 vs 동기화 End-to-End 월클록 시간)와 CPU에서 레이아웃 변환 비용과 연산 비용을 분리 계측하고, Element-wise, Reduction, MatMul, Conv2d, 그리고 사전학습 `ResNet-18`의 P50/P95/P99 지연 시간·Peak VRAM·수치 동등성을 정량 보고한다.
4. `Channels Last`가 유리한 조건(CUDA FP16 배치 Conv2d/ResNet-18, CPU oneDNN)과 오히려 역전되거나 비효율적인 조건(FP32 단일 Conv2d 변환 포함, FP32 `ResNet-18`, `batch_size=1` 동적 autocast, MatMul 불필요 `.contiguous()`)을 왜곡 없이 분석한다.

## 기존 저장소 모듈 재사용 구조

| 재사용 모듈 | 역할 |
|---|---|
| `cvwb.env.bootstrap(create_dirs=True)` | `torch` 임포트 전 모델 가중치 및 실행 캐시 경로를 저장소 루트 하위로 고정한다. |
| `cvwb.datasets.loaders.LocalImagenetteDataset` | 로컬 `datasets/imagenette/imagenette2-320/val` 이미지를 복사 없이 로드한다. |
| `cvwb.models.load_model("resnet18", ...)` | 로컬 캐시된 사전학습 `ResNet-18` 가중치를 일관된 어댑터로 적재·해제한다. |
| `tools.benchmark.runner` | `measure_latency_and_vram()`(CUDA Event + 동기화 E2E P50/P95/P99), `collect_environment_metadata()`, `cleanup_model_memory()`를 재사용한다. |

## 디렉터리 구성

- `exp_01_01_layout_copy.py`: Part A~D 계측, 수치 동등성 검증, CSV/JSON/PNG 생성을 수행하는 재현 가능한 Python 모듈 및 CLI이다.
- `01_01_tensor_layout_and_copy.ipynb`: 9단계 표준 구조로 작성한 학습·실험 노트북이다(`outputs: []` 상태로 커밋한다).
- `REPORT_01_01.md`: RTX 3070 8 GB CUDA 및 CPU 실측 CSV/JSON을 기반으로 작성한 정량 분석 보고서이다.

## 재현 명령

### 1. CLI 전체 계측 (RTX 3070 CUDA FP32/FP16 + CPU FP32)

```powershell
python experiments/01_tensor_scope/exp_01_01_layout_copy.py --device cuda --include-cpu
```

### 2. CPU 전용 폴백 실행

```powershell
python experiments/01_tensor_scope/exp_01_01_layout_copy.py --device cpu --batch-size 8
```

### 3. 빠른 스모크 실행 (사전학습 가중치 없이 반복 축소)

```powershell
python experiments/01_tensor_scope/exp_01_01_layout_copy.py --device cpu --batch-size 4 --cpu-warmup 1 --cpu-iters 3 --no-pretrained
```

### 4. 단위 테스트 및 헤드리스 노트북 실행

```powershell
pytest tests/test_benchmark.py tests/test_exp_01_01_tensor_layout.py -v
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.kernel_name=donghyunlab --output-dir runs/experiments/01_tensor_scope/exp_01_01 experiments/01_tensor_scope/01_01_tensor_layout_and_copy.ipynb
```

## 산출물 매니페스트 (`runs/experiments/01_tensor_scope/exp_01_01/`, Git 무시)

| 파일명 | 내용 |
|---|---|
| `env_metadata.json` | Python/OS/PyTorch/CUDA/cuDNN/GPU/TF32 설정 및 데이터셋 메타데이터이다. |
| `part_a_tensor_ops.csv` | Part A 12개 텐서 연산의 형상, 스트라이드, 오프셋, 공유/복사 여부 및 오류 기록이다. |
| `part_b_imagenette_pipeline.csv` | Part B 실제 Imagenette 320 RGB 파이프라인 7단계 메모리 추적 결과이다. |
| `part_c_op_benchmarks.csv` | Part C 72개 조건(CUDA FP32/FP16, CPU FP32) 연산자·변환 비용 벤치마크 결과이다. |
| `part_d_resnet18_benchmarks.csv` | Part D 20개 조건 사전학습 `ResNet-18` GPU/E2E 지연 시간·VRAM·정확도 비교 결과이다. |
| `fig01_layout_conversion_vs_conv2d.png` | 레이아웃 변환 비용 대 Conv2d 순수 연산 및 변환+연산 비교 차트이다. |
| `fig02_operator_layout_comparison.png` | Element-wise, Reduction, MatMul, Conv2d의 레이아웃 민감도 비교 차트이다. |
| `fig03_resnet18_layout_gpu_vs_e2e.png` | `ResNet-18`의 CUDA Event 커널 시간 대 End-to-End 월클록 시간 비교 차트이다. |
| `01_01_tensor_layout_and_copy.ipynb` | 헤드리스 실행 결과(인라인 PNG 포함)가 저장되는 실행 완료 노트북 사본이다. |
