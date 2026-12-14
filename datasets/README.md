# Datasets Directory

이 디렉터리는 프로젝트의 공식 데이터셋 메타데이터([`registry.yaml`](registry.yaml))와 로컬 다운로드 데이터를 관리한다.

## 저장 구조

모든 데이터셋은 저장소 루트 기준 상대 경로(`./datasets`) 아래에 `registry.yaml`의 `storage_subdir` 규칙에 따라 저장된다. 저장 루트는 환경 변수 `CVWB_DATA_ROOT` 또는 `configs/paths.local.yaml`로 재정의할 수 있다.

```text
datasets/
├── registry.yaml              # 공식 데이터셋 메타데이터 레지스트리 (Git 추적)
├── README.md                  # 본 문서 (Git 추적)
├── cifar10/                   # raw 아카이브 + 추출 디렉터리 (Git 제외)
├── cifar100/                  # raw 아카이브 + 추출 디렉터리 (Git 제외)
├── cifar10_c/                 # CIFAR-10-C .npy 배열 (Git 제외)
├── imagenette/                # Imagenette 2 320px (Git 제외)
├── coco/                      # COCO 2017 이미지 및 JSON 어노테이션 (Git 제외)
├── pascal_voc/                # PASCAL VOC 2007/2012 VOCdevkit (Git 제외)
├── mot17/                     # MOT17 시퀀스 및 추적 어노테이션 (Git 제외)
├── davis2017/                 # DAVIS 2017 프레임 및 PNG 마스크 (Git 제외)
├── bop/
│   ├── lm/                    # BOP LineMOD (Git 제외)
│   ├── ycbv/                  # BOP YCB-Video (Git 제외)
│   └── tless/                 # BOP T-LESS (Git 제외)
├── open_images_v7/            # Open Images V7 명시적 dataset_dir 다운로드 (Git 제외)
└── fiftyone_zoo/              # FiftyOne Zoo 기본 캐시 루트 (FIFTYONE_DATASET_ZOO_DIR, Git 제외)
```

## 데이터 보존 및 Git 정책

- **원본 불변 원칙**: 다운로드된 원본 아카이브(`.tar.gz`, `.tgz`, `.zip` 등)와 추출된 공식 파일 구조는 수정하지 않고 그대로 보존한다. 전처리 산출물이나 캐시는 `./runs/cache` 등 별도 경로에 기록한다.
- **공개 저장소 보호**: `datasets/registry.yaml`과 `datasets/README.md`를 제외한 모든 하위 데이터셋 폴더, 아카이브, 임시 파일(`.part`), 매니페스트(`.cvwb_manifest.json`)는 `.gitignore`에 의해 Git 추적에서 엄격히 제외된다. COCO, PASCAL VOC, MOT17, DAVIS 등 재배포가 제한된 이미지 샘플은 절대 커밋하지 않는다.
- 상세한 데이터셋별 공식 출처, 라이선스, 용량, 스키마 규약, 어노테이션 구조 및 부분 다운로드 가이드는 [`docs/DATASET_REGISTRY.md`](../docs/DATASET_REGISTRY.md)를 참고한다.
