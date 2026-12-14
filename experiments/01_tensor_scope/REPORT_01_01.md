# Experiment 01-01 보고서: 텐서 메모리 레이아웃, 암묵적 복사 및 `Channels Last` 성능 분석

본 보고서는 `experiments/01_tensor_scope/exp_01_01_layout_copy.py --device cuda --include-cpu`의 실측 산출물(`runs/experiments/01_tensor_scope/exp_01_01/{env_metadata.json, part_a_tensor_ops.csv, part_b_imagenette_pipeline.csv, part_c_op_benchmarks.csv, part_d_resnet18_benchmarks.csv}`)을 근거로 PyTorch 텐서의 물리적 메모리 레이아웃, 암묵적·명시적 복사, 그리고 연산자·모델 수준 추론 지연 시간을 정량 분석한 결과이다.

---

## 1. 측정 환경 및 통제 변수

| 항목 | 실측값 (`env_metadata.json`) |
|---|---|
| OS / CPU | `Windows-10-10.0.26300-SP0` / `AMD64 Family 25 Model 33 Stepping 2, AuthenticAMD` |
| Python | `3.11.9` |
| PyTorch / Torchvision | `2.14.1+cu126` / `0.29.1+cu126` |
| GPU / VRAM / SM | `NVIDIA GeForce RTX 3070` / `8,191 MiB` / Compute Capability `8.6` (Ampere) |
| CUDA Runtime / cuDNN | `12.6` / `91002` |
| TF32 설정 | `tf32_matmul_enabled=False`, `tf32_cudnn_enabled=True` |
| cuDNN 모드 | `cudnn_benchmark=False`, `cudnn_deterministic=False` |
| 시드 / 배치 크기 | `seed=42`, GPU `batch_size=32` (ResNet-18은 `1`과 `32`), CPU Part C `batch_size=8` / Part D `batch_size=1` |
| 반복 횟수 | GPU `warmup=20, measure=100`, CPU `warmup=5, measure=30` |
| 데이터셋 입력 | 로컬 `imagenette_320_val` 32장 (첫 이미지 `tench`, `477×320`, ImageNet idx `0`) |
| 타이밍 기준 | GPU 커널 시간은 `torch.cuda.Event`, End-to-End(E2E) 시간은 동기화 포함 `time.perf_counter()`로 분리 계측한다. |

---

## 2. Part A: Strided 주소 공식, 무복사 뷰 대 암묵적·명시적 복사

PyTorch 텐서는 1차원 연속 버퍼(`untyped_storage()`) 위에 논리적 `(shape, stride, storage_offset)` 메타데이터를 결합하여 다차원 인덱싱을 수행한다. 임의의 좌표 $(i_0, \dots, i_{d-1})$에 대한 물리 바이트 오프셋은 다음과 같다.

$$\text{byte\_offset}(i_0, \dots, i_{d-1}) = \left(\text{storage\_offset} + \sum_{k=0}^{d-1} i_k \cdot \text{stride}_k\right) \times \text{element\_size}$$

기준 텐서 `(2, 3, 4, 5)` `float32`에 대해 12개 연산을 실행한 결과, 오류가 발생하는 `view_noncontiguous_error`를 제외한 11개 텐서 모두에서 `verify_strided_offset_formula()`가 100% 일치(`offset_formula_verified=True`, `max_abs_error=0.0`)함을 확인한다.

| 연산 (`operation`) | `shape` | `stride` | `offset` | `memory_format` | 저장소 공유 | 복사 발생 | 핵심 관찰 |
|---|---|---|---:|---|---|---|---|
| `base_nchw` | `(2, 3, 4, 5)` | `(60, 20, 5, 1)` | 0 | `contiguous_nchw` | True | False | 기준 연속 NCHW 텐서이다. |
| `view_contiguous` | `(2, 3, 20)` | `(60, 20, 1)` | 0 | `contiguous_nchw` | True | False | 연속 텐서의 무복사 뷰이다. |
| `transpose_hw` | `(2, 3, 5, 4)` | `(60, 20, 1, 5)` | 0 | `non_contiguous` | True | False | H/W 축 교환 무복사 뷰이며 비연속이다. |
| `permute_nhwc_view` | `(2, 4, 5, 3)` | `(60, 5, 1, 20)` | 0 | `non_contiguous` | True | False | 논리적 NHWC 형상이지만 물리 배치는 여전히 NCHW이다. |
| `view_noncontiguous_error` | — | — | — | `error` | False | False | `RuntimeError`: 비연속 스트라이드에 대한 `view(-1)` 호출이 거부된다. |
| `reshape_contiguous` | `(2, 60)` | `(60, 1)` | 0 | `contiguous_nchw` | True | False | 스트라이드 호환 시 무복사 뷰를 반환한다. |
| `reshape_noncontiguous` | `(2, 60)` | `(60, 1)` | 0 | `contiguous_nchw` | False | **True** | 비연속 입력에 대해 **암묵적 복사(implicit copy)**를 수행한다. |
| `contiguous_on_contiguous` | `(2, 3, 4, 5)` | `(60, 20, 5, 1)` | 0 | `contiguous_nchw` | True | False | 이미 연속이면 무복사 no-op이다. |
| `contiguous_on_noncontiguous` | `(2, 3, 5, 4)` | `(60, 20, 4, 1)` | 0 | `contiguous_nchw` | False | **True** | 새 NCHW 저장소를 할당하고 원소를 재배치한다. |
| `slice_offset` | `(2, 2, 2, 3)` | `(60, 20, 5, 1)` | **27** | `non_contiguous` | True | False | `[:, 1:, 1:3, 2:]` 슬라이싱으로 `storage_offset=27` 무복사 뷰가 생성된다. |
| `expand_stride_zero` | `(3, 4)` | **`(0, 1)`** | 0 | `non_contiguous` | True | False | `stride=0` 브로드캐스트 뷰이다. `exp[0,1]=99` 대입 시 3개 행이 동시 변조되며 `exp.add_(1.0)`은 `RuntimeError`를 발생시킨다. |
| `to_channels_last` | `(2, 3, 4, 5)` | **`(60, 1, 15, 3)`** | 0 | `channels_last` | False | **True** | 논리 형상 `(2,3,4,5)`를 유지하면서 물리 배치를 NHWC `(HWC, 1, WC, C)`로 복사 변환한다. |

핵심 구분점은 `permute(0, 2, 3, 1)`와 `to(memory_format=torch.channels_last)`의 차이이다. `permute`는 논리 형상을 `(N, H, W, C)`로 바꾸지만 물리 버퍼를 복사하지 않아 비연속 뷰가 되며, `to(memory_format=torch.channels_last)`는 논리 형상을 `(N, C, H, W)`로 유지한 채 채널 스트라이드를 `1`로 재배치하는 물리 복사를 수행한다.

---

## 3. Part B: 실제 Imagenette 320 RGB 이미지 파이프라인 추적

로컬 Imagenette 320 검증 분할(`tench`, `320×477×3` uint8) 32장을 전처리할 때 각 단계의 메모리 공유와 복사 경계는 다음과 같다.

| 단계 (`stage`) | `shape` | `stride` | `dtype` | `memory_format` | 이전 단계 공유 | 복사 발생 | NumPy 포인터 일치 |
|---|---|---|---|---|---|---|---|
| `1_pil_to_numpy_hwc_uint8` | `(320, 477, 3)` | `(1431, 3, 1)` | `uint8` | `numpy_c_hwc` | False | True | True |
| `2_torch_from_numpy_hwc` | `(320, 477, 3)` | `(1431, 3, 1)` | `uint8` | `contiguous_nchw` | **True** | False | **True** |
| `3_permute_2_0_1_chw_view` | `(3, 320, 477)` | `(1, 1431, 3)` | `uint8` | `non_contiguous` | **True** | False | **True** |
| `4_contiguous_chw_copy` | `(3, 320, 477)` | `(152640, 477, 1)` | `uint8` | `contiguous_nchw` | False | **True** | False |
| `5_batch_nchw_float32` | `(32, 3, 224, 224)` | `(150528, 50176, 224, 1)` | `float32` | `contiguous_nchw` | False | True | False |
| `6_batch_channels_last` | `(32, 3, 224, 224)` | `(150528, 1, 672, 3)` | `float32` | `channels_last` | False | **True** | False |
| `7_batch_noncontiguous_nchw` | `(32, 3, 224, 224)` | `(150528, 50176, 1, 224)` | `float32` | `non_contiguous` | False | True | False |

`torch.from_numpy()`는 CPU 메모리를 복사하지 않고 NumPy C-연속 HWC 버퍼를 직접 공유하며, 뒤따르는 `permute(2, 0, 1)` 역시 스트라이드만 `(1, 1431, 3)`으로 변경하는 무복사 뷰이다. 실제 데이터 복사는 `.contiguous()`를 호출해 CHW 스트라이드 `(152640, 477, 1)`로 패킹하거나, 배치 정규화 이후 `to(memory_format=torch.channels_last)`로 NHWC 스트라이드 `(150528, 1, 672, 3)`을 생성할 때 발생한다.

---

## 4. Part C: 연산자별 메모리 레이아웃 및 변환 비용 벤치마크

Part C 전체 72개 측정 조건(RTX 3070 CUDA FP32/FP16 `batch=32`, CPU FP32 `batch=8`) 모두 기준 출력과 수치 동등성(`allclose_ok=True`)을 통과한다.

### 4.1 레이아웃 변환 비용 (순수 복사·재배치 지연 시간)

| 장치 / 정밀도 | 텐서 형상 | `noncontig → contig` P50 (P95 / P99) ms | `NCHW → NHWC` P50 (P95 / P99) ms | `NHWC → NCHW` P50 (P95 / P99) ms |
|---|---|---:|---:|---:|
| CUDA FP32 (`bs=32`) | `(32, 3, 224, 224)` | `0.1331` (`0.1412` / `0.1534`) | `0.1229` (`0.1382` / `0.5105`) | `0.1228` (`0.1328` / `0.6525`) |
| CUDA FP32 (`bs=32`) | `(32, 64, 56, 56)` | `0.1538` (`0.1649` / `0.1855`) | `0.1559` (`0.1673` / `0.1964`) | `0.1607` (`0.1755` / `0.2166`) |
| CUDA FP16 (`bs=32`) | `(32, 3, 224, 224)` | `0.1072` (`0.1268` / `0.6303`) | `0.0805` (`0.0951` / `0.6466`) | `0.0783` (`0.1292` / `0.2842`) |
| CUDA FP16 (`bs=32`) | `(32, 64, 56, 56)` | `0.0915` (`0.1375` / `0.4598`) | `0.1164` (`0.1253` / `0.6526`) | `0.1423` (`0.1573` / `0.1706`) |
| CPU FP32 (`bs=8`) | `(8, 3, 224, 224)` | `0.1895` (`0.2070` / `0.2096`) | `0.5287` (`0.6741` / `0.9350`) | `0.1370` (`0.2330` / `0.2630`) |
| CPU FP32 (`bs=8`) | `(8, 64, 56, 56)` | `0.1886` (`0.4351` / `0.4602`) | `0.2563` (`0.6437` / `0.9840`) | `0.5526` (`1.2195` / `1.6145`) |

CUDA에서 `(32, 64, 56, 56)` 텐서의 NCHW↔NHWC 변환은 FP32 기준 약 `0.156 ms`, FP16 기준 약 `0.116 ms`가 소요된다. 단일 연산 호출마다 이 변환을 반복하면 소형 연산의 이득을 즉시 잠식할 수 있는 규모이다.

### 4.2 Conv2d 레이아웃 비교 (`3×3` 특징층 및 `7×7` Stem)

| 장치 / 정밀도 | 연산 | 변형 (`layout_variant`) | GPU P50 (ms) | GPU P95 / P99 (ms) | E2E P50 (ms) | `max_abs_diff` | NCHW 대비 |
|---|---|---|---:|---:|---:|---:|---:|
| CUDA FP16 (`bs=32`) | `conv2d_64x64_k3` | `nchw_contiguous` | `0.3928` | `0.4544` / `0.8870` | `0.4430` | `0.0` | 기준 (1.00×) |
| CUDA FP16 (`bs=32`) | `conv2d_64x64_k3` | `nchw_noncontiguous` | `0.4456` | `0.5282` / `1.3010` | `0.4888` | `0.0` | 1.13× 느림 |
| CUDA FP16 (`bs=32`) | `conv2d_64x64_k3` | `channels_last_compute_only` | **`0.2736`** | `0.2969` / `0.8605` | `0.3123` | `0.0` | **1.44× 빠름** |
| CUDA FP16 (`bs=32`) | `conv2d_64x64_k3` | `channels_last_convert_plus_compute` | `0.3352` | `0.3427` / `0.8422` | `0.3734` | `0.0` | **1.17× 빠름** |
| CUDA FP16 (`bs=32`) | `conv2d_stem_3x64_k7` | `nchw_contiguous` | `0.8614` | `1.0228` / `1.6124` | `0.9021` | `0.0` | 기준 (1.00×) |
| CUDA FP16 (`bs=32`) | `conv2d_stem_3x64_k7` | `nchw_noncontiguous` | `0.9299` | `1.7300` / `1.7647` | `0.9643` | `0.0` | 1.08× 느림 |
| CUDA FP16 (`bs=32`) | `conv2d_stem_3x64_k7` | `channels_last_compute_only` | **`0.4838`** | `0.5408` / `1.2033` | `0.5230` | `0.0` | **1.78× 빠름** |
| CUDA FP16 (`bs=32`) | `conv2d_stem_3x64_k7` | `channels_last_convert_plus_compute` | `0.5415` | `0.8510` / `1.3103` | `0.5893` | `0.0` | **1.59× 빠름** |
| CUDA FP32 (`bs=32`) | `conv2d_64x64_k3` | `nchw_contiguous` | `0.5949` | `0.6516` / `1.3173` | `0.6280` | `0.0` | 기준 (1.00×) |
| CUDA FP32 (`bs=32`) | `conv2d_64x64_k3` | `nchw_noncontiguous` | `0.7207` | `0.9198` / `1.4578` | `0.7549` | `0.0` | 1.21× 느림 |
| CUDA FP32 (`bs=32`) | `conv2d_64x64_k3` | `channels_last_compute_only` | `0.5890` | `0.6120` / `1.3554` | `0.6287` | `0.0` | 1.01× (유사) |
| CUDA FP32 (`bs=32`) | `conv2d_64x64_k3` | `channels_last_convert_plus_compute` | **`0.6909`** | `0.7407` / `1.4372` | `0.7312` | `0.0` | **16.1% 느림** |
| CUDA FP32 (`bs=32`) | `conv2d_stem_3x64_k7` | `nchw_contiguous` | `0.8407` | `1.1956` / `1.6559` | `0.8789` | `0.0` | 기준 (1.00×) |
| CUDA FP32 (`bs=32`) | `conv2d_stem_3x64_k7` | `channels_last_compute_only` | `0.7377` | `0.8261` / `1.2651` | `0.7902` | `0.0023145` | **1.14× 빠름** |
| CUDA FP32 (`bs=32`) | `conv2d_stem_3x64_k7` | `channels_last_convert_plus_compute` | `0.8107` | `1.3348` / `1.6309` | `0.8649` | `0.0023145` | 1.04× 빠름 |
| CPU FP32 (`bs=8`) | `conv2d_64x64_k3` | `nchw_contiguous` | `5.4253` | `5.8468` / `5.8770` | `5.4253` | `0.0` | 기준 (1.00×) |
| CPU FP32 (`bs=8`) | `conv2d_64x64_k3` | `nchw_noncontiguous` | `5.8237` | `6.6110` / `6.6658` | `5.8237` | `0.0` | 1.07× 느림 |
| CPU FP32 (`bs=8`) | `conv2d_64x64_k3` | `channels_last_compute_only` | **`4.6551`** | `5.0013` / `5.2089` | `4.6551` | `3.6e-06` | **1.17× 빠름** |
| CPU FP32 (`bs=8`) | `conv2d_64x64_k3` | `channels_last_convert_plus_compute` | `5.0257` | `5.5782` / `5.6647` | `5.0257` | `3.6e-06` | **1.08× 빠름** |
| CPU FP32 (`bs=8`) | `conv2d_stem_3x64_k7` | `nchw_contiguous` | `7.7947` | `8.3195` / `9.2991` | `7.7947` | `0.0` | 기준 (1.00×) |
| CPU FP32 (`bs=8`) | `conv2d_stem_3x64_k7` | `nchw_noncontiguous` | `8.0464` | `9.6782` / `10.0098` | `8.0464` | `0.0` | 1.03× 느림 |
| CPU FP32 (`bs=8`) | `conv2d_stem_3x64_k7` | `channels_last_compute_only` | **`5.8902`** | `7.0307` / `8.9567` | `5.8902` | `0.0` | **1.32× 빠름** |
| CPU FP32 (`bs=8`) | `conv2d_stem_3x64_k7` | `channels_last_convert_plus_compute` | `6.4621` | `7.2799` / `8.6946` | `6.4621` | `0.0` | **1.21× 빠름** |

> **수치 정밀도 및 정밀도 모드 참고**: CUDA FP32 `conv2d_stem_3x64_k7`의 `channels_last` 오차(`max_abs_diff=0.0023145`)가 CPU FP32(`3.6e-06`) 대비 크게 나타나는 이유는 Ampere RTX 3070에서 `tf32_cudnn_enabled=True`가 활성화되어 cuDNN Tensor Core 합성곱 커널이 10-bit 가수(mantissa)의 TF32 정밀도를 사용하기 때문이다. 또한 Part C의 `float16`은 입력과 가중치를 순수 `torch.float16`으로 직접 캐스팅한 계측이며, Part D의 `fp16`은 FP32 마스터 가중치 위에 `torch.amp.autocast("cuda", dtype=torch.float16)`을 적용한 계측이다.

### 4.3 Element-wise, Reduction, MatMul 비교

| 카테고리 | 연산 / 변형 | CUDA FP32 P50 (ms) | CUDA FP16 P50 (ms) | CPU FP32 P50 (ms) | 핵심 관찰 |
|---|---|---:|---:|---:|---|
| Element-wise | `nchw_contiguous` | `0.4144` | `0.2270` | `0.6884` | CUDA에서는 메모리 대역폭 지배로 세 레이아웃이 사실상 동일하다. |
| Element-wise | `nchw_noncontiguous` | `0.4113` | `0.2261` | `0.7170` | CUDA TensorIterator가 선형화하여 비연속 페널티가 미미하다. |
| Element-wise | `channels_last` | `0.4148` | `0.2247` | **`0.5564`** | CPU에서는 AVX/캐시 접근 패턴으로 1.24× 단축된다. |
| Reduction | `nchw_sum_dim3_stride1` | `0.1108` | `0.1069` | `0.2323` | 내측 축(stride=1) 축소는 병렬 리덕션 단위당 동기화 비용이 크다. |
| Reduction | `nchw_sum_dim2_stride56` | `0.0983` | `0.0662` | `0.0760` | 외측 스트라이드 축소가 SIMD/Warp 코얼레싱과 잘 결합한다. |
| Reduction | `nchw_sum_dim1_stride3136` | `0.0949` | `0.0664` | `0.0926` | 출력 원소마다 인접 스레드가 연속 공간을 읽어 GPU/CPU 모두 빠르다. |
| Reduction | `channels_last_sum_dim1_stride1` | `0.1014` | `0.0971` | `0.2149` | 동일 채널 축소라도 `stride=1`이 되면 내측 리덕션 경로를 타며 느려진다. |
| MatMul | `contiguous_ab` | `0.0907` | `0.0730` | `1.5201` | 표준 row-major GEMM 기준선이다. |
| MatMul | `transposed_view_zero_copy` | `0.0946` | `0.0961` | **`1.4982`** | cuBLAS/BLAS가 `transB` 플래그로 전치 뷰를 무복사 처리한다. |
| MatMul | `transposed_copy_plus_compute` | **`0.1164`** | **`0.1284`** | **`2.1247`** | 불필요한 `.contiguous()` 복사가 GPU FP32 **+23%**, GPU FP16 **+34%**, CPU **+42%** 지연 페널티를 추가한다. |

---

## 5. Part D: 사전학습 `ResNet-18` 추론 벤치마크 (Imagenette 320)

로컬 캐시된 `resnet18`(`ResNet18_Weights.DEFAULT`)을 실제 Imagenette 320 배치(`bs=1`, `bs=32`)로 평가한 결과, 모든 20개 조건에서 `top1_match_rate_vs_nchw_fp32 = 1.0`(100% 예측 일치), `gt_top1_acc = 1.0` (`bs=1`) / `0.875` (`bs=32`, 28/32 정답)을 유지한다.

| 장치 / 정밀도 / 배치 | 레이아웃 변형 | 변환 P50 (ms) | GPU P50 (ms) | GPU P95 / P99 (ms) | E2E P50 (ms) | FPS (GPU / E2E) | Peak VRAM (MB) | `max_logit_diff` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| CUDA FP32 `bs=1` | `nchw_contiguous` | `0.0000` | `2.9966` | `3.9989` / `4.8912` | `3.0322` | `309.5` / `305.9` | `64.49` | `0.000000` |
| CUDA FP32 `bs=1` | `nchw_noncontiguous_input` | `0.0000` | `2.9905` | `3.7615` / `4.2374` | `3.0258` | `320.5` / `316.9` | `64.49` | `0.000000` |
| CUDA FP32 `bs=1` | `channels_last_compute_only` | `0.0000` | `3.0694` | `4.8375` / `5.8196` | `3.1048` | `287.9` / `284.6` | `64.62` | `0.009025` |
| CUDA FP32 `bs=1` | `channels_last_convert_plus_compute` | `0.0566` | `3.0889` | `3.7313` / `3.9699` | `3.1260` | `311.7` / `308.2` | `65.19` | `0.009025` |
| CUDA FP16 `bs=1` | `nchw_contiguous` | `0.0000` | `3.8145` | `4.3337` / `5.0116` | `3.8518` | `255.0` / `252.6` | `81.43` | `0.011243` |
| CUDA FP16 `bs=1` | `nchw_noncontiguous_input` | `0.0000` | `3.8996` | `4.7324` / `5.2631` | `3.9363` | `246.7` / `244.4` | `81.43` | `0.011243` |
| CUDA FP16 `bs=1` | `channels_last_compute_only` | `0.0000` | `3.4439` | `4.0072` / `4.0704` | `3.4822` | `284.2` / `281.1` | `79.20` | `0.013161` |
| CUDA FP16 `bs=1` | `channels_last_convert_plus_compute` | `0.0565` | `3.4541` | `4.0157` / `4.2993` | `3.4924` | `283.0` / `280.0` | `79.77` | `0.013161` |
| CUDA FP32 `bs=32` | `nchw_contiguous` | `0.0000` | **`13.9181`** | `14.6568` / `14.8014` | `13.9663` | `2289.9` / `2280.6` | `304.31` | `0.000000` |
| CUDA FP32 `bs=32` | `nchw_noncontiguous_input` | `0.0000` | `14.2595` | `14.8054` / `14.9010` | `14.3172` | `2250.4` / `2240.6` | `304.31` | `0.000000` |
| CUDA FP32 `bs=32` | `channels_last_compute_only` | `0.0000` | `14.4031` | `15.1492` / `15.2837` | `14.4454` | `2214.3` / `2207.0` | `304.56` | `0.020900` |
| CUDA FP32 `bs=32` | `channels_last_convert_plus_compute` | `0.1261` | `14.9940` | `15.3019` / `15.5974` | `15.0486` | `2149.7` / `2140.8` | `322.94` | `0.020900` |
| CUDA FP16 `bs=32` | `nchw_contiguous` | `0.0000` | `8.5839` | `9.3749` / `9.6691` | `8.6267` | `3691.3` / `3672.3` | `229.71` | `0.019295` |
| CUDA FP16 `bs=32` | `nchw_noncontiguous_input` | `0.0000` | `8.8210` | `9.5740` / `9.8027` | `8.8615` | `3652.9` / `3625.2` | `238.90` | `0.019295` |
| CUDA FP16 `bs=32` | `channels_last_compute_only` | `0.0000` | **`6.4868`** | `7.4749` / `7.6249` | **`6.5274`** | **`4687.7`** / **`4661.5`** | **`220.27`** | `0.019987` |
| CUDA FP16 `bs=32` | `channels_last_convert_plus_compute` | `0.1230` | `6.9353` | `7.7794` / `8.0458` | `6.9762` | `4556.2` / `4527.6` | `238.65` | `0.019987` |
| CPU FP32 `bs=1` | `nchw_contiguous` | `0.0000` | `19.5371` | `21.6585` / `22.5744` | `19.5371` | `50.4` / `50.4` | `0.00` | `0.000000` |
| CPU FP32 `bs=1` | `nchw_noncontiguous_input` | `0.0000` | `19.2138` | `20.2758` / `21.8554` | `19.2138` | `51.8` / `51.8` | `0.00` | `0.000000` |
| CPU FP32 `bs=1` | `channels_last_compute_only` | `0.0000` | **`17.8955`** | `19.2884` / `20.1605` | **`17.8955`** | **`55.8`** / **`55.8`** | `0.00` | `0.000009` |
| CPU FP32 `bs=1` | `channels_last_convert_plus_compute` | `0.0839` | `17.8112` | `19.8715` / `41.1962` | `17.8112` | `52.5` / `52.5` | `0.00` | `0.000009` |

GPU 커널 시간과 E2E 시간의 격차는 모든 CUDA `ResNet-18` 조건에서 약 `0.035~0.055 ms` 수준으로 일관되게 관측되며, 이는 Python 디스패치와 `torch.cuda.synchronize()` 호스트 동기화 오버헤드를 정량적으로 드러낸다.

Part D 해석 시 다음 세 가지 시스템 세부 사항을 함께 고려한다.

1. **TF32에 의한 FP32 로짓 차이**: CUDA FP32 `channels_last`의 `max_logit_diff`(`0.0090`~`0.0209`)가 CPU FP32(`0.000009`)보다 큰 이유는 `tf32_cudnn_enabled=True` 조건에서 cuDNN이 NCHW와 NHWC에 서로 다른 10-bit 가수 TF32 커널을 선택하기 때문이다. 모든 조건에서 `top1_match_rate_vs_nchw_fp32 = 1.0`으로 분류 결정은 100% 일치한다.
2. **AMP `autocast`의 FP16 VRAM 증가와 `mean` 기반 FPS**: Part D의 `fp16`은 FP32 마스터 가중치를 유지한 채 `torch.amp.autocast("cuda", dtype=torch.float16)`으로 연산 시 캐스팅하므로, `bs=1`에서 FP16 캐시 가중치가 병존하여 Peak VRAM(`81.43 MB`)이 FP32(`64.49 MB`)보다 높게 측정된다(순수 `torch.float16` 캐스팅인 Part C와 대비된다). 또한 표의 `FPS`는 `P50`이 아니라 `mean` 지연 시간 기준(`1000 / mean_ms * batch_size`)으로 산출하므로, `bs=1` `channels_last_compute_only`(`P50=3.0694 ms`, `P99=5.8196 ms`, `mean=3.4738 ms`)처럼 tail 분포가 긴 경우 `P50` 대비 낮은 `287.9 FPS`가 기록된다.
3. **사전 할당된 벤치마크 입력 버퍼 기준선**: Part D 측정 루프는 4개 변형 실행 전에 3개의 GPU 입력 텐서(`x_nchw`, `x_noncontig`, `x_nhwc`)를 미리 GPU에 상주시켜 두므로, `bs=32` Peak VRAM 절대값에는 상수 기준선(`약 36.75 MB = 2 × 18.375 MB`)이 공통으로 포함된다. 따라서 변형 간 상대 VRAM 증감은 공정하게 비교되며, 절대값은 사전 할당된 벤치마크 입력 버퍼를 포함한 수치로 해석한다.

---

## 6. 조건별 성능 역전 및 실패 사례 분석

### 6.1 `Channels Last (NHWC)`가 명확히 승리하는 조건

1. **RTX 3070 CUDA FP16 + 충분한 배치(`bs=32`)**: Ampere Tensor Core는 NHWC 레이아웃에서 메모리 재정렬 없이 연산을 직접 수행하므로 `conv2d_64x64_k3` **1.44×**, `conv2d_stem_3x64_k7` **1.78×**, `ResNet-18` 전체 **1.32×**(`8.5839 → 6.4868 ms`, `4,687.7 FPS`, Peak VRAM도 `229.71 → 220.27 MB`로 감소) 가속된다. 특히 18개 합성곱 계층 전체에 걸쳐 `0.1230 ms`의 입력 1회 변환 비용이 상각(amortize)되므로 `convert_plus_compute`(`6.9353 ms`)도 NCHW 대비 **1.24×** 빠르다.
2. **CPU FP32 추론(oneDNN)**: `conv2d_64x64_k3` **1.17×**, `conv2d_stem_3x64_k7` **1.32×**, `ResNet-18 bs=1` **1.09×**(`19.5371 → 17.8955 ms`) 개선된다.

### 6.2 성능 역전 및 비효율 사례 (실측 기반 경고)

1. **CUDA FP32 단일 Conv2d 변환 포함 시 16.1% 역전**: `conv2d_64x64_k3` FP32에서 순수 연산은 NCHW `0.5949 ms` vs NHWC `0.5890 ms`로 1% 미만 차이에 불과하지만, `0.1559 ms` 변환 비용이 더해지면 `0.6909 ms`로 **16.1% 느려진다**.
2. **CUDA FP32 `ResNet-18 bs=32`에서 3.5%~7.7% 역전**: TF32 cuDNN 활성 상태(`tf32_cudnn_enabled=True`)의 FP32 `ResNet-18`에서는 NCHW `13.9181 ms`가 `channels_last_compute_only` (`14.4031 ms`, **+3.5% 느림**) 및 `convert_plus_compute` (`14.9940 ms`, **+7.7% 느림**, Peak VRAM `304.31 → 322.94 MB`)보다 빠르다. 따라서 FP32 추론에서는 무조건 `channels_last`를 적용하지 않고 FP16/AMP와 함께 적용할 때만 실질적 이득을 얻는다.
3. **CUDA `batch_size=1` 동적 `autocast(float16)` 역전**: `ResNet-18 bs=1`에서는 FP32 NCHW(`2.9966 ms`, `64.49 MB`)가 FP16 NCHW(`3.8145 ms`, `81.43 MB`) 및 FP16 NHWC(`3.4439 ms`, `79.20 MB`)보다 빠르고 메모리도 적게 사용한다. 소배치에서는 `autocast`의 연산자별 동적 캐스팅·디스패치 오버헤드가 Tensor Core 연산 절감량을 초과하기 때문이다.
4. **MatMul에서의 불필요한 `.contiguous()` 복사 페널티**: 전치된 행렬 `B.t()`는 cuBLAS/BLAS가 `transB` 플래그로 무복사 처리하므로 `transposed_view_zero_copy`가 `contiguous_ab`와 대등하다. 반면 방어적으로 `.contiguous()`를 호출하면 GPU FP32 **+23%**, GPU FP16 **+34%**, CPU **+42%** 지연 페널티가 발생한다.
5. **정확성·안정성 실패 함정**:
   - 비연속 텐서에 `view()`를 호출하면 즉시 `RuntimeError`가 발생하며, `reshape()`은 오류 없이 **암묵적 복사**를 유발해 숨은 메모리·시간 병목이 된다.
   - `expand()`의 `stride=0` 뷰에 원소 대입(`exp[0, 1] = 99`)을 수행하면 동일 저장소를 공유하는 모든 행이 동시에 변조되며, `exp.add_(1.0)` 같은 인플레이스 연산은 `RuntimeError`를 발생시킨다.

---

## 7. 참고 문헌

- Yang, E. Z. (2019). *PyTorch Internals*. http://blog.ezyang.com/2019/05/pytorch-internals/
- PyTorch Official Documentation — *Tensor Views* & *Memory Format (Channels Last) Tutorial*: https://pytorch.org/docs/stable/tensor_view.html , https://pytorch.org/tutorials/intermediate/memory_format_tutorial.html
- NVIDIA Deep Learning Performance Guide — *Convolutional Layers & Tensor Core NHWC Layout*: https://docs.nvidia.com/deeplearning/performance/dl-performance-convolutional/index.html
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). *Deep Residual Learning for Image Recognition*. CVPR 2016. arXiv:1512.03385. https://arxiv.org/abs/1512.03385
