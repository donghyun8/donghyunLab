# 공식 데이터셋 레지스트리 명세 (`DATASET_REGISTRY`)

본 문서는 `donghyunLab` 컴퓨터 비전 및 신경망 워크벤치에서 사용하는 9개 계열(12개 레지스트리 항목) 공식 데이터셋의 출처, 라이선스, 용량, 체크섬 정책, 스키마 규약, 어노테이션 디렉터리 구조 및 부분 다운로드 방식을 정리한다. 기계 가독형 정본 메타데이터는 [`datasets/registry.yaml`](../datasets/registry.yaml)에 정의되어 있다.

## 1. 전체 데이터셋 요약

| ID | 데이터셋 | 주요 태스크 | 백엔드 | 우선순위 | 기본 획득 (`default_download`) | 부분 다운로드 | 재배포 허용 |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: |
| `cifar10` | CIFAR-10 | Image Classification | `http` | High | O (`all`) | X | X |
| `cifar100` | CIFAR-100 | Image Classification | `http` | High | O (`all`) | X | X |
| `cifar10_c` | CIFAR-10-C | Robustness / Classification | `http` | Medium | X | X | O |
| `imagenette_320` | Imagenette 2 (320px) | Image Classification | `http` | High | O (`all`) | X | X |
| `coco2017` | MS COCO 2017 | Detection / Inst. Seg / Keypoints | `http` | High | O (`val2017`, `annotations_trainval2017`) | O | X |
| `pascal_voc` | PASCAL VOC 2007 & 2012 | Detection / Sem. Seg | `http` | Medium | X | O | X |
| `mot17` | MOT17 | Multi-Object Tracking | `http` | Medium | X | X | X |
| `davis2017` | DAVIS 2017 | Video Object Segmentation | `http` | Medium | X | O | X |
| `bop_lm` | BOP LineMOD (LM) | 6D Pose / 3D Detection | `huggingface` | Medium | X | O | O |
| `bop_ycbv` | BOP YCB-Video (YCB-V) | 6D Pose / 3D Detection | `huggingface` | Low | X | O | O |
| `bop_tless` | BOP T-LESS | 6D Pose / 3D Detection | `huggingface` | Low | X | O | O |
| `open_images_v7` | Open Images V7 | Detection / Seg / Classification | `fiftyone_zoo` | Low | X | O | X |

## 2. 용량 요약 및 우선 획득 세트

모든 HTTP 및 Hugging Face 아카이브의 용량은 공식 엔드포인트의 `Content-Length` 및 Hugging Face Hub API에서 실측한 정확한 바이트 수(`size_bytes`)와 이를 2진 단위(`1 MiB = 1,048,576 B`, `1 GiB = 1,024 MiB`)로 환산한 값이다.

### 우선 획득 세트 (`default_download: true`)

워크벤치 초기 부트스트랩 및 핵심 실습(합성곱, CNN 학습, 백본 비교, 객체 탐지·분할 평가)을 즉시 수행할 수 있도록 경량 핵심 세트만 기본 다운로드 대상으로 지정한다.

| 데이터셋 / 스플릿 | 정확 바이트 (`size_bytes`) | 압축 용량 (MiB) | 압축 해제 후 추정 (MiB) | 체크섬 유형 |
| :--- | ---: | ---: | ---: | :--- |
| `cifar10` / `all` | 170,498,071 | 162.6 | 177.0 | `md5` (공식) |
| `cifar100` / `all` | 169,001,437 | 161.2 | 177.0 | `md5` (공식) |
| `imagenette_320` / `all` | 341,663,724 | 325.8 | 342.0 | `null` (미공개) |
| `coco2017` / `val2017` | 815,585,330 | 777.8 | 788.0 | `null` (미공개) |
| `coco2017` / `annotations_trainval2017` | 252,907,541 | 241.2 | 796.0 | `null` (미공개) |
| **우선 세트 합계** | **1,749,656,103** | **1,668.6 MiB (~1.63 GiB)** | **~2,280.0 MiB (~2.23 GiB)** | — |

### 전체 레지스트리 스플릿 용량 개요

| 데이터셋 ID | 스플릿 구성 요약 | 전체 압축 용량 (2진 단위) |
| :--- | :--- | ---: |
| `cifar10` | `all` (162.6 MiB) | 162.6 MiB |
| `cifar100` | `all` (161.2 MiB) | 161.2 MiB |
| `cifar10_c` | `corruptions` (2,783.3 MiB, 비압축 `.tar`) | 2.72 GiB |
| `imagenette_320` | `all` (325.8 MiB) | 325.8 MiB |
| `coco2017` | `val2017` (777.8 MiB) + `annotations_trainval2017` (241.2 MiB) + `train2017` (18.01 GiB) + `test2017` (6.19 GiB) | 25.19 GiB |
| `pascal_voc` | `voc2007_trainval` (438.7 MiB) + `voc2007_test` (430.1 MiB) + `voc2012_trainval` (1,907.0 MiB) | 2.71 GiB |
| `mot17` | `all` (5,588.7 MiB) | 5.46 GiB |
| `davis2017` | `trainval_480p` (794.2 MiB) + `trainval_fullres` (2,820.0 MiB) | 3.53 GiB |
| `bop_lm` | `base` + `models` (13.1 MiB) + `test_bop19` (1.56 GiB) + `train_pbr` (20.30 GiB) + `test_all` (9.60 GiB) | 31.47 GiB |
| `bop_ycbv` | `base` + `models` (500.3 MiB) + `test_bop19` (629.6 MiB) + `train_pbr` (19.54 GiB) + `test_all` (13.94 GiB) + `train_synt` (20.07 GiB) + `train_real` (70.52 GiB, 2볼륨) | 125.18 GiB |
| `bop_tless` | `base` + `models` (31.9 MiB) + `test_primesense_bop19` (787.1 MiB) + `train_primesense` (2.32 GiB) + `train_render_reconst` (2.68 GiB) + `train_pbr` (21.41 GiB) + `test_primesense_all` (7.76 GiB) | 34.97 GiB |
| `open_images_v7` | `validation_sample` (~150 MiB) / `validation` (~12 GiB) / `test` (~36 GiB) / `train` (~513 GiB) | ~561 GiB |

## 3. 레지스트리 스키마 규약 (`schema_version: "1.1"`)

`datasets/registry.yaml`은 최상위 `datasets` 맵의 키를 데이터셋 고유 ID로 사용하며, 백엔드별 필수 필드를 다음과 같이 고정한다.

- **데이터셋 공통 필수 필드**: `name`, `version`, `homepage`, `tasks`, `license`, `license_url`, `redistribution_allowed`, `annotation_format`, `storage_subdir`, `download_backend`, `partial_download_supported`, `priority`, `citation`, `splits`.
- **스플릿 공통 필수 필드**: `size_bytes`, `compressed_size_mib`, `uncompressed_size_mib`, `checksum_type`, `checksum`, `extract_mode` (`tar` | `zip` | `manual_multipart` | `none`), `extract_to`, `strip_prefix`, `extract_root`, `default_download`, `description`. 선택 필드로 `aliases`(예: `coco2017.annotations_trainval2017`의 `annotations`), `mirror_url`, `multipart_group`을 지원한다.
- **백엔드별 스플릿 필수 필드**:
  - `http`: `url`, `filename`, `size_bytes` (정확한 정수 바이트).
  - `huggingface`: `repo_id`, `repo_type`, `filename`, `allow_patterns`, `size_bytes`.
  - `fiftyone_zoo`: `zoo_dataset`, `zoo_split`, `label_types`, `default_max_samples` (`size_bytes: null`, `extract_mode: "none"`).

## 4. 공식 출처 및 라이선스 정책

공개 GitHub 저장소 운영 시 라이선스 위반을 방지하기 위해 모든 원시 데이터는 `.gitignore`로 차단하며, 특히 재배포 불가 데이터셋의 이미지 샘플을 저장소나 노트북 출력에 커밋하지 않는다.

| 데이터셋 ID | 공식 홈페이지 | 라이선스 및 사용 제약 |
| :--- | :--- | :--- |
| `cifar10`, `cifar100` | [cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html) | 명시적 오픈 라이선스 없음(학술·연구 목적 관행). 원본 이미지의 재배포 금지. |
| `cifar10_c` | [zenodo.org/records/2535967](https://zenodo.org/records/2535967) | **CC BY 4.0**. 출처 표기 시 연구 및 파생 활용 가능. |
| `imagenette_320` | [github.com/fastai/imagenette](https://github.com/fastai/imagenette) | 메타데이터·스크립트는 **Apache-2.0**, 개별 이미지는 ImageNet 원저작권 약관 적용(재배포 제한). |
| `coco2017` | [cocodataset.org](https://cocodataset.org/) | 어노테이션은 **CC BY 4.0**, 이미지는 Flickr 개별 CC 라이선스(비상업적 NC 조건 다수 포함). 이미지 재배포 금지. |
| `pascal_voc` | [host.robots.ox.ac.uk/pascal/VOC/](http://host.robots.ox.ac.uk/pascal/VOC/) | 이미지는 Flickr 이용 약관 적용(`flickr terms of use`); 어노테이션 및 Devkit의 별도 라이선스는 공식 페이지에 미명시(공식 약관 참고, 재배포 금지). |
| `mot17` | [motchallenge.net/data/MOT17/](https://motchallenge.net/data/MOT17/) | **CC BY-NC-SA 3.0** (비상업적 학술 연구 전용). 재배포 금지. |
| `davis2017` | [davischallenge.org](https://davischallenge.org/) | **CC BY-NC 4.0** (`davischallenge.org` 공식 페이지 JSON-LD 메타데이터에 `creativecommons.org/licenses/by-nc/4.0` 명시; `code.html`은 연구 목적 사용 안내). 재배포 금지. |
| `bop_lm` | [bop.felk.cvut.cz/datasets/](https://bop.felk.cvut.cz/datasets/) / [HF `bop-benchmark/lm`](https://huggingface.co/datasets/bop-benchmark/lm) | **CC BY 4.0**. |
| `bop_ycbv` | [bop.felk.cvut.cz/datasets/](https://bop.felk.cvut.cz/datasets/) / [HF `bop-benchmark/ycbv`](https://huggingface.co/datasets/bop-benchmark/ycbv) | **MIT**. |
| `bop_tless` | [bop.felk.cvut.cz/datasets/](https://bop.felk.cvut.cz/datasets/) / [HF `bop-benchmark/tless`](https://huggingface.co/datasets/bop-benchmark/tless) | **CC BY 4.0**. |
| `open_images_v7` | [storage.googleapis.com/openimages/web/index.html](https://storage.googleapis.com/openimages/web/index.html) | 어노테이션은 **CC BY 4.0**, 이미지는 Flickr **CC BY 2.0**(개별 원작자 권리 확인 필요, 저장소 내 재배포 금지). |

## 5. 체크섬, 압축 해제 및 엔드포인트 검증 유의사항

1. **체크섬 임의 기재 금지 원칙**: 공식 배포처가 체크섬을 제공하지 않는 데이터셋(`imagenette_320`, `coco2017`, `mot17`, `davis2017`, `open_images_v7`)은 임의의 해시를 기재하지 않고 `checksum: null`로 둔다. 대신 HTTP/HF 스플릿에는 실측된 `size_bytes`를 기록하여 1차 다운로드 무결성을 검증하며, 다운로더는 최초 다운로드 시 계산된 SHA-256을 로컬 매니페스트(`.cvwb_manifest.json`)에 저장해 이후 재검증에 사용한다.
2. **공식 검증 체크섬 제공 항목**:
   - `cifar10`, `cifar100`: University of Toronto 공식 배포 및 `torchvision` 표준 MD5.
   - `cifar10_c`: Zenodo API(`records/2535967`) 공식 MD5.
   - `pascal_voc`: Oxford 공식 아카이브 및 `torchvision` 표준 MD5. Oxford 서버가 불안정할 경우를 대비해 `pjreddie.com` 미러 URL(`mirror_url`)을 병기한다.
   - `bop_lm`, `bop_ycbv`, `bop_tless`: Hugging Face Hub Git LFS 공식 SHA-256.
3. **BOP 아카이브 접두사 정규화 (`strip_prefix`)**: 실제 ZIP 엔트리 확인 결과, BOP의 `*_base.zip` 아카이브는 내부에 최상위 `<dataset>/` 폴더(`lm/`, `ycbv/`, `tless/`)를 포함하는 반면 `*_models.zip`, `*_test_*.zip`, `*_train_*.zip`은 최상위 폴더 없이 `models/`, `models_cad/`, `test/`, `train_pbr/`를 바로 담고 있다. 따라서 `base` 스플릿에만 `strip_prefix`를 지정하여 추출 시 `bop/lm/lm/` 형태의 이중 중첩을 방지한다.
4. **프로토콜 및 인증 주의**:
   - `coco2017`의 공식 이미지 호스트(`http://images.cocodataset.org/...`)는 커스텀 도메인에 대한 유효한 HTTPS 인증서를 제공하지 않으므로 HTTP 엔드포인트를 사용한다.
   - `mot17`은 `https://motchallenge.net/data/MOT17.zip`에서 직접 HTTP 접근이 확인되었으나, 서버 정책 변경이나 트래픽 제한 시 공식 포털 로그인 후 수동 배치가 필요할 수 있다.

## 6. 데이터셋별 어노테이션 및 디렉터리 구조

### 6.1 CIFAR-10 / CIFAR-100 (`cifar10`, `cifar100`)

```text
datasets/cifar10/cifar-10-batches-py/
├── batches.meta               # label_names (10개 클래스명)
├── data_batch_1 .. 5          # Python pickle dict: b'data' (10000x3072 uint8), b'labels'
└── test_batch                 # 테스트 10,000장

datasets/cifar100/cifar-100-python/
├── meta                       # fine_label_names (100), coarse_label_names (20)
├── train                      # 50,000장 (fine_labels, coarse_labels)
└── test                       # 10,000장
```

### 6.2 CIFAR-10-C (`cifar10_c`)

```text
datasets/cifar10_c/CIFAR-10-C/
├── labels.npy                 # (50000,) int64 정답 레이블 (severity 1~5 순서로 10,000장씩 5회 반복)
├── gaussian_noise.npy         # (50000, 32, 32, 3) uint8
├── motion_blur.npy            # 이하 총 19종 열화 파일
└── ...
```

### 6.3 Imagenette 2 320px (`imagenette_320`)

ImageFolder 표준 구조를 따른다.

```text
datasets/imagenette/imagenette2-320/
├── noisy_imagenette.csv
├── train/
│   ├── n01440764/             # ImageNet WordNet synset별 클래스 폴더 (10개)
│   └── ...
└── val/
    ├── n01440764/
    └── ...
```

### 6.4 MS COCO 2017 (`coco2017`)

```text
datasets/coco/
├── val2017/                   # 000000000139.jpg ... (5,000장)
├── train2017/                 # 선택 다운로드 (118,287장)
├── test2017/                  # 선택 다운로드 (40,670장)
└── annotations/
    ├── instances_train2017.json       # images, annotations(bbox, segmentation, area, iscrowd), categories
    ├── instances_val2017.json
    ├── person_keypoints_train2017.json
    ├── person_keypoints_val2017.json
    ├── captions_train2017.json
    └── captions_val2017.json
```

### 6.5 PASCAL VOC 2007 & 2012 (`pascal_voc`)

```text
datasets/pascal_voc/VOCdevkit/
├── VOC2007/                   # 또는 VOC2012/
│   ├── Annotations/           # 이미지별 .xml (object/name, bndbox[xmin, ymin, xmax, ymax], difficult)
│   ├── ImageSets/
│   │   ├── Main/              # train.txt, val.txt, trainval.txt, test.txt
│   │   └── Segmentation/
│   ├── JPEGImages/            # 원본 RGB JPEG
│   ├── SegmentationClass/     # 클래스별 팔레트 PNG 마스크
│   └── SegmentationObject/    # 인스턴스별 팔레트 PNG 마스크
```

### 6.6 MOT17 (`mot17`)

```text
datasets/mot17/MOT17/
├── train/
│   ├── MOT17-02-FRCNN/        # 시퀀스 x 탐지기(DPM, FRCNN, SDP) 조합
│   │   ├── seqinfo.ini        # frameRate, seqLength, imWidth, imHeight
│   │   ├── img1/              # 000001.jpg ...
│   │   ├── det/det.txt        # <frame>, -1, <bb_left>, <bb_top>, <bb_w>, <bb_h>, <conf>, -1, -1, -1
│   │   └── gt/gt.txt          # <frame>, <id>, <bb_left>, <bb_top>, <bb_w>, <bb_h>, <conf>, <class>, <vis>
│   └── ...
└── test/                      # det/det.txt 포함, gt/ 미포함
```

### 6.7 DAVIS 2017 (`davis2017`)

```text
datasets/davis2017/DAVIS/
├── JPEGImages/
│   ├── 480p/<sequence>/00000.jpg ...
│   └── Full-Resolution/<sequence>/00000.jpg ...
├── Annotations/
│   ├── 480p/<sequence>/00000.png ...       # 8-bit indexed palette PNG (0=배경, 1..N=객체 ID)
│   └── Full-Resolution/<sequence>/00000.png ...
└── ImageSets/2017/
    ├── train.txt              # 60 시퀀스
    └── val.txt                # 30 시퀀스
```

### 6.8 BOP 6D Pose Benchmark (`bop_lm`, `bop_ycbv`, `bop_tless`)

`base` 스플릿 추출 시 내부 `<dataset>/` 접두사를 제거(`strip_prefix`)하여 모든 아카이브가 단일 루트(`datasets/bop/<name>/`) 아래에 정렬되도록 구성한다.

```text
datasets/bop/<lm|ycbv|tless>/
├── camera*.json               # lm: camera.json / ycbv: camera_uw.json, camera_cmu.json / tless: camera_primesense.json
├── test_targets_bop*.json     # BOP 공식 평가 대상 scene_id / im_id 목록
├── models/                    # lm, ycbv (tless는 models_cad/, models_reconst/, models_eval/)
│   ├── obj_000001.ply ...
│   └── models_info.json       # 객체 지름, 대칭 변환 정보
├── test/                      # lm, ycbv (tless는 test_primesense/)
│   └── 000001/
│       ├── rgb/               # RGB 프레임
│       ├── depth/             # 16-bit depth PNG
│       ├── mask/              # 객체별 전체 투영 마스크
│       ├── mask_visib/        # 가시 영역 마스크
│       ├── scene_camera.json  # 프레임별 cam_K, depth_scale
│       ├── scene_gt.json      # 프레임별 cam_R_m2c(3x3), cam_t_m2c(3x1), obj_id
│       └── scene_gt_info.json # bbox_obj, bbox_visib, visib_fract
└── train_pbr/                 # 선택 다운로드 (BlenderProc4BOP PBR 합성 학습 세트)
```

### 6.9 Open Images V7 (`open_images_v7`)

전역 `FIFTYONE_DATASET_ZOO_DIR`는 `./datasets/fiftyone_zoo`로 설정하여 다른 Zoo 데이터셋과 충돌하지 않도록 분리하고, Open Images V7 다운로드 시에는 `dataset_dir="<data_root>/open_images_v7"`을 명시적으로 전달한다.

```text
datasets/open_images_v7/
├── validation/                # 또는 test/, train/
│   ├── data/                  # 선택된 <image_id>.jpg
│   ├── labels/
│   │   ├── detections.csv     # ImageID, LabelName, XMin, XMax, YMin, YMax ...
│   │   ├── segmentations.csv  # MaskPath, BoxID, BoxXMin ...
│   │   └── masks/             # 인스턴스 이진 PNG 마스크
│   └── metadata/
│       ├── classes.csv        # LabelName(MID) -> DisplayName 매핑
│       └── hierarchy.json     # 클래스 계층 구조
```

## 7. 부분 다운로드 가이드

- **COCO 2017**: 전체 25.19 GiB 대신 `--splits val2017 annotations_trainval2017`(별칭 `annotations` 지원, 총 ~1.0 GiB)만 우선 다운로드하여 탐지·분할 추론, 평가(mAP) 및 시각화 실습에 사용한다. `train2017`은 대규모 파인튜닝이 필요할 때만 추가한다.
- **PASCAL VOC**: 빠른 탐지·분할 실험에는 `voc2007_trainval` + `voc2007_test`(총 868.8 MiB)만 선택 다운로드할 수 있다.
- **DAVIS 2017**: 공식 벤치마크 표준 해상도인 `trainval_480p`(794.2 MiB)를 우선 사용하고, 고해상도 분석이 필요할 때만 `trainval_fullres`(2.75 GiB)를 추가한다.
- **BOP (`bop_lm`, `bop_ycbv`, `bop_tless`)**: `huggingface_hub`의 `hf_hub_download` / `allow_patterns`를 사용하여 전체 수십~수백 GiB를 내려받지 않고 `base`, `models`, `test_bop19`(또는 `test_primesense_bop19`)만 선택적으로 내려받아 3D 메시 시각화 및 6D 포즈 추론을 수행한다.
  - **`bop_ycbv` `train_real` 분할 아카이브 주의**: Hugging Face 50 GB 단일 파일 제한으로 인해 `ycbv_train_real.z01`(첫 번째 데이터 볼륨, 45.0 GiB)과 `ycbv_train_real.zip`(중앙 디렉터리를 포함한 마지막 볼륨, 25.5 GiB) 두 볼륨으로 분할되어 있다. 레지스트리에서는 두 스플릿을 `multipart_group: train_real`, `extract_mode: manual_multipart`로 묶어 함께 다운로드하도록 정의한다. Python 표준 `zipfile` 모듈은 멀티볼륨 ZIP을 해제하지 못하므로 7-Zip(`7z x ycbv_train_real.zip`) 또는 `zip -s 0 ycbv_train_real.zip --out merged.zip`으로 병합 후 해제한다.
  - Windows 환경에서는 깊은 하위 경로로 인한 `MAX_PATH`(260자) 초과를 방지하기 위해 `datasets/bop/<name>`과 같이 짧은 상대 경로를 유지한다.
- **Open Images V7**: 전체 데이터셋은 약 561 GiB에 달하므로 FiftyOne Zoo API(`fiftyone.zoo.load_zoo_dataset("open-images-v7", split="validation", dataset_dir="./datasets/open_images_v7", max_samples=500, classes=[...], label_types=["detections", "segmentations"])`)를 통해 필요한 클래스와 샘플 수만 부분 다운로드한다.
