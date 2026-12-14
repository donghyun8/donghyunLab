# 07. Vision Transformer & Foundation Backbones (`notebooks/07_transformer/`)

본 디렉터리는 03번 백본 비교 노트북(ViT-B/16)을 심화하여 계층형 비전 트랜스포머, 자기지도 학습(self-supervised learning) 표현, 멀티스케일 어텐션 탐지기를 분석하는 확장 영역이다.

## 예정 실험 주제

1. **전역 어텐션 vs 윈도우 어텐션 스케일링**: 입력 해상도를 $224^2 \rightarrow 384^2 \rightarrow 512^2$로 증가시킬 때 ViT의 $O(N^2)$ 연산·메모리 증가와 Swin Transformer의 국소 시프트 윈도우(shifted window) $O(N)$ 복잡도를 비교한다.
2. **자기지도 학습 특징맵 해석**: DINOv2 계열 패치 토큰의 PCA 시각화 및 최근접 이웃 매칭(k-NN)을 통해 지도 학습 백본 대비 객체 부위(part-level) 대응 특성을 분석한다.
3. **어텐션 기반 탐지기 수렴 및 소형 객체 한계**: 표준 DETR(단일 스케일 $C_5$)과 Deformable DETR(멀티스케일 희소 참조점 샘플링)의 소형 객체 $AP_S$ 격차를 비교한다.

## 대상 데이터셋 (`datasets/registry.yaml`)

- `imagenette_320`: 고해상도 입력 변화 및 패치 토큰 표현 분석에 사용한다.
- `coco2017`: 트랜스포머 기반 멀티스케일 객체 탐지 평가에 사용한다.
- `cifar10_c`: 일반 손상(corruptions) 환경에서 CNN과 ViT의 강건성(mCE) 비교에 사용한다.

## 배포 및 하드웨어 로드맵

- RTX 3070 8 GB VRAM 제약 하에서 `batch_size <= 16`(어텐션 맵 및 역전파 추출 시 `batch_size = 1`), `torch.nn.functional.scaled_dot_product_attention`(Flash/Memory-Efficient Attention) 적용 전후의 VRAM 절감 효과를 측정한다.
- 향후 Jetson Orin Nano(`jetson_orin_nano`) 배포를 목표로 LayerNorm/GELU/MultiheadAttention 연산자의 ONNX opset 17 변환 호환성과 TensorRT FP16 가속 한계를 검증한다.
