# Model Zoo

이 디렉터리는 프로젝트의 사전학습 모델 메타데이터 레지스트리([`registry.yaml`](registry.yaml))와 온디맨드 가중치 캐시(`./model_zoo/weights/`)를 관리한다.

## 저장 정책 및 디렉터리 구조

모든 사전학습 가중치는 최초 로드 시 온디맨드로 내려받으며, `cvwb.config`가 저장소 루트 기준으로 해석한 `<model_root>/<cache_subdir>`(기본값 `./model_zoo/weights/<backend>`) 아래에만 격리 저장한다. 가중치 루트 경로는 환경 변수 `CVWB_MODEL_ROOT` 또는 `configs/paths.local.yaml`로 재정의할 수 있다.

```text
model_zoo/
├── registry.yaml              # 공식 사전학습 모델 레지스트리 (Git 추적)
├── README.md                  # 본 문서 (Git 추적)
└── weights/                   # 온디맨드 가중치 캐시 (Git 제외)
    ├── torch/                 # Torchvision 및 PyTorch Hub 체크포인트 (TORCH_HOME)
    ├── timm/                  # timm 체크포인트 (TIMM_CACHE_DIR)
    ├── ultralytics/           # 명시적 <model_root>/ultralytics/<weights>.pt 파일
    └── huggingface/hub/       # Hugging Face transformers 체크포인트 (HF_HUB_CACHE)
```

- **현재 작업 디렉터리(CWD) 및 홈 디렉터리 격리**: `cvwb.models.load_model()`은 `torch`, `torchvision`, `timm`, `ultralytics`, `transformers`를 지연 임포트하기 전에 `cvwb.env.bootstrap(create_dirs=True)`를 호출한다. Ultralytics 모델에는 `<model_root>/ultralytics/<weights>` 절대 경로와 `project=<runs_root>/ultralytics`를 명시적으로 전달하여 저장소 루트나 노트북 작업 디렉터리에 `.pt` 파일이나 `runs/` 디렉터리가 생성되지 않도록 차단한다.
- **공개 저장소 보호**: `.gitignore`는 `model_zoo/weights/`와 모든 바이너리 체크포인트 확장자(`*.pt`, `*.pth`, `*.safetensors`, `*.bin`, `*.onnx`, `*.engine`)를 추적에서 제외한다. Git에는 `model_zoo/registry.yaml`과 `model_zoo/README.md`만 포함한다.

## 등록 모델 목록

| 모델 이름 | 태스크 | 라이브러리 | 모델 ID | 입력 크기 | `crop_pct` | 예상 VRAM (MB) | FP16 검증 |
| :--- | :--- | :--- | :--- | :--- | :---: | ---: | :---: |
| `resnet18` | classification | `torchvision` | `resnet18` | `[224, 224]` | `0.875` | 180 | 예 |
| `resnet50` | classification | `torchvision` | `resnet50` | `[224, 224]` | `0.875` | 350 | 예 |
| `mobilenet_v3_large` | classification | `torchvision` | `mobilenet_v3_large` | `[224, 224]` | `0.875` | 160 | 예 |
| `fasterrcnn_resnet50_fpn_v2` | detection | `torchvision` | `fasterrcnn_resnet50_fpn_v2` | 가변 | - | 950 | 아니오 |
| `vit_base_patch16_224` | classification | `timm` | `vit_base_patch16_224` | `[224, 224]` | `0.90` | 650 | 예 |
| `timm_resnet50` | classification | `timm` | `resnet50.a1_in1k` | `[224, 224]` | `0.95` | 350 | 예 |
| `yolo11n` | detection | `ultralytics` | `yolo11n` | `[640, 640]` | - | 220 | 예 |
| `yolov8n` | detection | `ultralytics` | `yolov8n` | `[640, 640]` | - | 220 | 예 |
| `detr_resnet50` | detection | `huggingface` | `facebook/detr-resnet-50` | 가변 | - | 780 | 아니오 |

### 전처리 및 FP16 주의사항

- **분류 모델 평가 전처리**: 분류 어댑터는 입력 이미지의 종횡비를 유지한 채 단변을 `round(min(H, W) / crop_pct)`로 리사이즈한 뒤 중앙 크롭(`CenterCrop`)과 채널 정규화를 수행한다. 이미 정규화된 텐서를 전달할 때는 `already_normalized=True`를 명시해야 한다.
- **FP16 호환성**: `fasterrcnn_resnet50_fpn_v2`와 `detr_resnet50`은 `fp16_verified: false`로 기록되어 있다. 미검증 모델을 CUDA `precision="fp16"`으로 실행하면 `RuntimeWarning`을 발생시키며, 실행 오류 또는 `NaN`/`Inf` 출력이 감지되면 결과를 무시하지 않고 `FP16InferenceError`를 발생시킨다.
- **자동 CPU 폴백**: CUDA를 사용할 수 없는 환경에서는 `device=None`(또는 `"auto"`, `"cuda"`)이 CPU로 폴백되며, CPU에서 `precision="fp16"`을 요청하면 경고와 함께 `"fp32"`로 전환한다.

## 사용법

### Python API

```python
from PIL import Image
from cvwb.models import load_model

image = Image.new("RGB", (320, 240), color=(128, 128, 128))

with load_model("resnet18", device="auto", precision="fp32", pretrained=True) as adapter:
    out = adapter.predict(image, topk=5)
    print(out.topk_labels[0], out.topk_scores[0].tolist())
```

- **분류(`predict()`)**: 배치 차원 `B`를 포함하는 `ClassificationOutput(logits, probs, topk_indices, topk_scores, topk_labels)`를 반환한다.
- **객체 검출(`predict()`)**: 단일 이미지 입력에 대해 `DetectionOutput(boxes_xyxy, scores, labels, label_names, raw_outputs)`를 반환하고, 배치 또는 시퀀스 입력에 대해 `list[DetectionOutput]`을 반환한다.
- **8 GB VRAM 순차 벤치마크**: 모델 전환 시 `adapter.unload()`(또는 `with load_model(...) as adapter:`)를 호출하면 모델을 CPU로 내리고 참조를 해제한 뒤 `torch.cuda.synchronize()`, `gc.collect()`, `torch.cuda.empty_cache()`를 순차 실행한다. 피크 VRAM을 기록할 때는 `unload()` 호출 전에 `torch.cuda.max_memory_allocated()`를 읽거나 `unload(reset_peak_stats=False)`를 사용한다.

### CLI 프리페치 및 단일 추론 검증

```powershell
# 등록된 전체 모델 목록 조회
python scripts/prefetch_model.py --list

# 개별 모델 메타데이터 및 로컬 캐시 경로 확인
python scripts/prefetch_model.py --info yolo11n

# 지정 모델 다운로드 및 GPU 단일 포워드 검증
python scripts/prefetch_model.py resnet18 yolo11n --device cuda

# 경량 모델 일괄 프리페치 (resnet18, mobilenet_v3_large, timm_resnet50, yolo11n)
python scripts/prefetch_model.py --all-lightweight --device auto
```
