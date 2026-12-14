# 05. Segmentation (`notebooks/05_segmentation/`)

본 디렉터리는 픽셀 단위 밀집 예측(dense prediction)을 다루는 의미론적 분할(semantic segmentation), 인스턴스 분할(instance segmentation), 비디오 객체 분할(video object segmentation, VOS) 실험을 위한 확장 영역이다.

## 예정 실험 주제

1. **Semantic Segmentation 경계 해상도 분석**: Dilated/Atrous Convolution(ASPP)과 인코더-디코더 스킵 연결이 객체 경계 IoU(Boundary IoU) 및 소형 객체 mIoU에 미치는 영향을 비교한다.
2. **Instance Segmentation 마스크 헤드 비교**: 2-Stage RoIAlign 기반(Mask R-CNN)과 1-Stage 프로토타입 마스크 기반(YOLO-Seg)의 마스크 품질 및 지연 시간 트레이드오프를 측정한다.
3. **Video Object Segmentation 시간적 일관성 분석**: 첫 프레임 마스크 프롬프트로부터 프레임 간 메모리 어텐션을 전파할 때 발생하는 가림(occlusion) 및 재등장(re-identification) 실패 조건을 분석한다.

## 대상 데이터셋 (`datasets/registry.yaml`)

- `pascal_voc`: 의미론적 분할 20개 클래스 기준선 평가에 사용한다.
- `coco2017`: 다중 객체 인스턴스 마스크(80개 클래스) 평가에 사용한다.
- `davis2017`: 480p 및 Full-Resolution 비디오 시퀀스의 $\mathcal{J}$(Region Jaccard)와 $\mathcal{F}$(Boundary F-measure) 지표 평가에 사용한다.

## 배포 및 하드웨어 로드맵

- 데스크톱 RTX 3070 8 GB(`rtx3070_8gb`)에서 배치 크기 4 이하, FP16 혼합 정밀도 조건으로 기준선을 검증한다.
- 향후 NVIDIA Jetson Orin Nano 8 GB 통합 메모리(`jetson_orin_nano`) 환경으로 이식하기 위해 ONNX Export 후 TensorRT FP16 엔진의 프레임당 지연 시간과 메모리 점유율을 측정한다.
