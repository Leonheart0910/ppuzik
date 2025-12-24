# Bristol 이미지 데이터셋 Manifest/누수 점검 + 그룹 단위 재분할

- Date: 2025-12-24
- Owner: junseok
- Status: Implemented

## 1. 배경 / 문제

현재 프로젝트는 여러 출처(Roboflow/Kaggle 등)의 Bristol Stool 이미지 데이터셋을 로컬에서 통합해 학습/평가에 사용한다.

이미 `sha256` 기준의 **완전 동일 중복**은 제거되었지만, 아래 문제가 남아 있다.

- **재인코딩/리사이즈/부분 크롭**된 동일(또는 준동일) 이미지가 `sha256`로는 잡히지 않는다.
- 이런 near-duplicate가 서로 다른 split(train/valid/test)에 섞이면 **데이터 누수(leakage)**로 평가가 무의미해진다.
- 누수 자동 점검이 없으면, 실험 결과가 “좋아 보이지만 재현/일반화가 안 되는” 상태가 반복된다.

따라서 학습 전 단계에서 아래를 자동화한다.

1) 데이터셋 전체에 대한 **manifest(해시/메타데이터) 생성**
2) split 간 **누수 자동 점검(leakage report + fail-fast)**
3) 중복/near-duplicate **클러스터(group) 단위**로 split을 다시 만드는 **Stratified Group Split**

## 2. 목표 (Goals)

- 데이터셋 파일들을 스캔해 `manifest.(parquet|csv|jsonl)`를 생성한다.
  - 최소 컬럼: `relpath, split, label, sha256, phash(or dhash), width, height, format, mode, source(optional)`
- split 간 중복/near-duplicate를 자동으로 검출하고 `leakage_report.json`을 생성한다.
  - `train∩test` 또는 `valid∩test` 누수가 1건이라도 있으면 기본 동작은 실패(exit code != 0)
- 중복/near-duplicate **클러스터 단위로** train/valid/test를 재분할하고 `splits.json`을 고정 산출물로 남긴다.
  - strata(층화): `label(1~7)`
  - group: `dup_cluster_id`(sha256 및 perceptual hash 기반 클러스터)
- 기본 동작은 **무저장(이미지 저장/업로드 없음)**, 로그에 이미지 원문/재식별 정보를 남기지 않는다.

## 3. 범위 제외 (Non-goals)

- 임베딩(CLIP/DINOv2) 기반 near-duplicate 탐지(후속 스펙으로 분리)
- Mixed/Ungradable 라벨 정책의 최종 확정(본 스펙에서는 “옵션”으로만 다룸)
- 모델 학습/평가/배포(MCP 서버) 구현(별도 스펙)

## 4. 전제 / 제약 (Assumptions & Constraints)

- 데이터는 로컬 `data/` 아래에 존재하며 Git에 커밋하지 않는다.
- 기본 타겟 데이터셋은 아래 형태를 우선 지원한다.
  - `data/processed/<dataset>/{train,valid,test}/Type-1..Type-7/*.jpg|png|webp`
  - `data/processed/<dataset>/metadata.csv`(존재 시 source/sha256 재사용)
- 외부 의존성은 최소화하되, 이미지 메타데이터/퍼셉추얼 해시 계산을 위해 `Pillow` 의존은 허용한다.

## 5. 사용자 시나리오

- Happy path:
  - 개발자가 `scripts/datasets/build_dataset_manifest.py`로 manifest를 만든다.
  - `scripts/datasets/check_dataset_leakage.py`로 누수 0건을 확인한다.
  - 필요 시 `scripts/datasets/resplit_dataset_stratified_group.py`로 재분할 데이터셋을 만든다.
  - 재분할 결과는 `splits.json`과 메타데이터로 재현 가능하다.
- Edge cases:
  - 이미지 로드 실패/깨진 파일 → 해당 row에 에러를 기록하고(또는 fail-fast 옵션) 보고서에 집계한다.
  - near-duplicate 클러스터 내 라벨 충돌 → 기본은 실패, 사람이 검토할 수 있도록 목록을 제공한다(필요 시 `--allow-label-conflicts`로 우회 가능).
  - 클래스 불균형이 심함 → split 비율이 목표에 정확히 맞지 않을 수 있으므로, 허용 오차/경고를 명시한다.

## 6. 기능 요구사항 (Functional Requirements)

### 6.1 Manifest 생성

- `scripts/datasets/build_dataset_manifest.py`
  - 입력: `--root <dataset_root>`
  - 출력: `--out <path>` (확장자 기반으로 parquet/csv/jsonl 선택)
  - 포함 필드:
    - 경로: `relpath`(dataset root 기준), `split`, `label`
    - 해시: `sha256`, `phash` 또는 `dhash`(명칭은 고정)
    - 이미지 메타: `width,height,format,mode,has_exif`
    - 소스: `source_dataset,source_relpath`(metadata.csv가 있으면)
  - 전처리 표준화(해시 계산용):
    - EXIF orientation 보정
    - RGB 변환
    - 고정 리사이즈(예: 512x512) 후 perceptual hash 계산(파라미터는 CLI로 노출)

### 6.2 누수 점검(Leakage report)

- `scripts/datasets/check_dataset_leakage.py`
  - 입력: manifest 파일 또는 `--root`(내부에서 manifest 생성)
  - 점검 항목:
    - split 간 `sha256` 중복(>0이면 fail)
    - split 간 perceptual hash 클러스터 중복(거리 기준 포함)
    - 클러스터 내 라벨 충돌(>0이면 fail)
  - 출력:
    - `leakage_report.json`
    - (선택) `leak_sha256.csv`, `leak_phash.csv`

### 6.3 그룹 단위 재분할(Stratified Group Split)

- `scripts/datasets/resplit_dataset_stratified_group.py`
  - 입력: manifest + `--ratios train valid test` + `--seed`
  - group 정의:
    - 1차: sha256 동일 그룹
    - 2차: perceptual hash 근접(해밍거리 ≤ τ) 그룹을 union
  - 라벨 충돌:
    - 기본은 fail-fast 하되, 빠른 실험을 위해 `--allow-label-conflicts`로 우회 가능
  - 출력:
    - `splits.json`(relpath → split)
    - (옵션) `--materialize-out <out_dir>`로 새 폴더 트리 생성(copy|symlink|hardlink)

## 7. 비기능 요구사항 (NFR)

- 성능:
  - 수백~수천 장 규모에서 1~2분 내 실행(노트북 CPU 기준) 목표
- 보안/프라이버시:
  - stdout/stderr에 이미지 바이트, base64, EXIF 원문을 출력하지 않는다.
  - 산출물에는 상대 경로를 기본으로 사용한다(절대 경로 기본 금지).
- 재현성:
  - 동일 입력 + 동일 seed/파라미터 → 동일 `splits.json` 생성

## 8. 데이터 / 인터페이스(선택)

- 기본 타겟:
  - `data/processed/bristol-roboflow-merged/` (이미 sha256 dedup 완료)
- 산출물 위치(예시):
  - `data/processed/bristol-roboflow-merged/manifest_v1.parquet`
  - `data/processed/bristol-roboflow-merged/leakage_report_v1.json`
  - `data/processed/bristol-roboflow-resplit-v1/` (materialize 사용 시)

## 9. 에러 처리 원칙

- 파괴적 동작(기존 out 삭제)은 `--force` 없이는 수행하지 않는다.
- 누수/라벨 충돌은 기본적으로 fail-fast 한다(실험 결과를 폐기하는 것이 안전).
- 의존성 미설치(Pillow/pyarrow 등)는 “설치 방법”을 함께 출력한다.

## 10. Acceptance Criteria (AC)

- [x] `docs/specs/2025-12-24-dataset-manifest-leakage-resplit.md`가 추가되어 있다.
- [x] `scripts/datasets/build_dataset_manifest.py`로 manifest를 생성할 수 있다.
- [x] `scripts/datasets/check_dataset_leakage.py`가 `leakage_report.json`을 만들고, 누수 발견 시 실패한다.
- [x] `scripts/datasets/resplit_dataset_stratified_group.py`가 `splits.json`을 생성하고(옵션으로 materialize), 그룹이 split을 가로지르지 않음을 보장한다.
- [x] 로그/산출물에 이미지 원문(바이너리/base64)이 포함되지 않는다.

## 11. Test Plan

- Unit:
  - 해밍거리 계산, union-find 클러스터링, stratified group split 로직을 단위 테스트한다.
- Integration:
  - 작은 임시 이미지 셋(테스트에서 생성)으로 manifest→누수검사→재분할 파이프라인이 동작하는지 확인한다.
- E2E/Manual:
  - 로컬 데이터(`data/processed/bristol-roboflow-merged/`)에 대해 누수 점검을 실행하고, 누수 발견 시 재분할로 해결한다.
  - 재분할 산출물(`data/processed/bristol-roboflow-resplit-v1/`)에서 `dhash_cross_split_clusters=0`을 확인한다.

## 12. 롤아웃 / 마이그레이션(선택)

- 기존 데이터셋을 변경하지 않고, 산출물은 `data/processed/*` 하위에 새로 생성한다.
- 재분할이 필요 없는 경우(near-duplicate가 없거나 허용 가능한 경우)에는 누수 점검만 수행한다.

## 13. 오픈 이슈 / 질문

- perceptual hash 방식(pHash vs dHash) 및 임계값(해밍거리 τ)의 초기 기본값은 무엇이 적절한가?
  - 현재 구현 기본값: dHash(64-bit, hash_size=8) + τ=6 (데이터에 맞춰 조정)
