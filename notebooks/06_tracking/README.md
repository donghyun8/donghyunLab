# 06. Multi-Object Tracking & 3D Pose (`notebooks/06_tracking/`)

본 디렉터리는 시계열 프레임 간 객체 정체성 유지(Multi-Object Tracking, MOT)와 3D 강체 자세 추정(6D Object Pose Estimation) 파이프라인을 다루는 확장 영역이다.

## 예정 실험 주제

1. **Tracking-by-Detection 연관 전략 비교**: 탐지 결과를 Kalman Filter 예측과 Hungarian 매칭으로 연결하는 SORT/ByteTrack 계열에서 저신뢰도 박스 2단계 매칭이 ID Switch(IDSW)와 HOTA에 미치는 영향을 분석한다.
2. **가림 및 카메라 모션 실패 조건 재현**: 밀집 보행자 환경에서 탐지 누락, 비선형 이동, 외관 유사성으로 인한 궤적 단절(Fragmentation)과 ID 전환 사례를 정량·정성적으로 기록한다.
3. **RGB-D 6D 자세 추정 및 포인트클라우드 시각화**: Open3D(`cvwb.viz.toolchain`)를 활용해 BOP 3D CAD 메쉬(`.ply`)와 깊이(depth) 기반 정합 오차(ADD / ADD-S, VSD)를 진단한다.

## 대상 데이터셋 (`datasets/registry.yaml`)

- `mot17`: 보행자 다중 객체 추적 표준 벤치마크(HOTA, MOTA, IDF1, IDSW) 평가에 사용한다.
- `bop_lm`, `bop_ycbv`, `bop_tless`: 텍스처 부족 산업 부품 및 혼잡 실내 장면의 RGB-D 6D 자세 추정과 Open3D 기하 시각화에 사용한다.

## 배포 및 하드웨어 로드맵

- 실시간 추적 파이프라인은 1-Stage 탐지기(YOLO11n)와 경량 연관기를 결합하여 RTX 3070에서 30 FPS 이상을 기준으로 검증한다.
- 향후 Jetson Orin Nano(`jetson_orin_nano`)에서 DeepStream 또는 TensorRT 기반 탐지-추적 파이프라인으로 확장하며, 카메라 입력 지연과 파이프라인 큐 병목을 프로파일링한다.
