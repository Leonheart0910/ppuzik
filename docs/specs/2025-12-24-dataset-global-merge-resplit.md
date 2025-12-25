# Bristol 이미지 데이터셋 전역 병합(Global merge) + dedup + 재분할(resplit)

- Date: 2025-12-24
- Owner: junseok
- Status: Implemented

## 1. 배경 / 문제

현재 학습 가능한 데이터는 여러 출처로 흩어져 있다.

- Roboflow 3종(폴더 포맷) → `data/processed/bristol-roboflow-merged/`(sha256 dedup 포함)
- Kaggle `tomerzilbershtein/bristol-stool-categorized-photos`
- Kaggle `dmoneyballer/type1~6`

하지만 baseline 학습을 진행하기 전에, 소스 간 중복(특히 재인코딩/리사이즈/부분 크롭)으로 인한
데이터 누수/평가 왜곡을 방지하기 위해 **전역(Global) 기준으로 dedup/클러스터링 후 재분할**된 단일 데이터셋이 필요하다.

## 2. 목표 (Goals)

- Roboflow + Kaggle 2종 데이터를 하나의 학습용 데이터셋으로 병합한다.
- 전역 기준으로:
  - `sha256` 기준 **exact duplicate** 제거
  - `dHash` 기반 **near-duplicate 클러스터링**을 수행해 그룹(group) 단위로 split을 결정한다.
- 결과를 `data/processed/` 하위에 재현 가능한 형태로 생성한다.
  - 출력: `train/valid/test/Type-1..Type-7/` 구조
  - `metadata.csv`, `_PREPARE_METADATA.json`, `_DUPLICATES.json` 생성
- Day 5 baseline 학습의 기본 입력 데이터셋으로 사용한다.

## 3. 범위 제외 (Non-goals)

- 임베딩(CLIP/DINOv2) 기반 near-duplicate 탐지(후속)
- Mixed/Ungradable 정책의 최종 확정(기본 제외, 옵션 포함만 제공)
- 소스별 라이선스/모델 카드 작성(별도 문서 작업)

## 4. 전제 / 제약 (Assumptions & Constraints)

- 데이터는 로컬 `data/` 하위에 존재하며 Git에는 커밋하지 않는다.
- 민감 이미지이므로 로그/산출물에 이미지 원문(바이너리/base64)을 남기지 않는다.
- 초기 구현은 `dHash(64-bit)` + `threshold=6`를 기본값으로 사용하되, CLI로 조정 가능해야 한다.

## 5. 사용자 시나리오

- Happy path:
  - 개발자가 전역 병합 스크립트를 실행한다.
  - `data/processed/bristol-global-resplit-v1/`이 생성된다.
  - 동일 입력/파라미터로 재실행 시 동일 결과(파일명/메타데이터/분할)가 생성된다.
- Edge cases:
  - Kaggle 데이터 미다운로드 → 어떤 경로가 필요한지와 해결 방법을 출력한다.
  - Mixed 폴더가 포함됨 → 기본은 제외, `--include-mixed`로만 포함.
  - 라벨 파싱 실패(예: 예상치 못한 폴더명) → fail-fast

## 6. 기능 요구사항 (Functional Requirements)

- `scripts/datasets/prepare_bristol_global_dataset.py` 제공
  - 입력(기본값):
    - `--roboflow-root data/processed/bristol-roboflow-merged`
    - `--kaggle-bristol-root data/external/bristol-stool-categorized-photos/Training`
    - `--dmoneyballer-root data/external/dmoneyballer`
  - 라벨 매핑:
    - `Type-1..Type-7`, `Type 1..Type 7`, `type1..type7` → 1..7
    - Mixed는 라벨 None 처리, 기본 제외
  - dedup:
    - sha256 동일 파일은 1개만 남김(대표 선택은 deterministic)
    - sha256 동일 그룹에서 라벨 충돌이 있으면 fail
  - near-duplicate 클러스터링:
    - dHash(64-bit) 해밍거리 ≤ `--dhash-threshold`이면 같은 클러스터로 union
    - 클러스터는 split을 가로지르지 않도록 group 단위로 split 배정
  - split:
    - 기본 비율 `0.8/0.1/0.1`, seed 고정
    - stratified group split: strata=label(1..7), group=near-dup 클러스터
  - 출력:
    - `--out data/processed/bristol-global-resplit-v1`
    - 폴더 구조: `<split>/Type-<N>/<sha_prefix>.<ext>`
    - `metadata.csv`(최소: `relpath,label,split,sha256,dhash,source_dataset,source_relpath,duplicate_count`)
    - `_PREPARE_METADATA.json`, `_DUPLICATES.json`

## 7. 비기능 요구사항 (NFR)

- 성능: 수백~천 장 규모에서 수 분 내 완료(노트북 CPU 기준)
- 보안/프라이버시: 로그에 이미지 원문/EXIF 원문을 출력하지 않는다.
- 재현성: seed/파라미터/버전 정보를 메타데이터로 남긴다.

## 8. 데이터 / 인터페이스(선택)

- 입력 소스(기본):
  - Roboflow processed: `data/processed/bristol-roboflow-merged/`
  - Kaggle bristol categorized: `data/external/bristol-stool-categorized-photos/Training/`
  - Kaggle dmoneyballer: `data/external/dmoneyballer/type1..type6`
- 출력(기본):
  - `data/processed/bristol-global-resplit-v1/`

## 9. 에러 처리 원칙

- 파괴적 동작(기존 out 삭제)은 `--force` 없이는 수행하지 않는다.
- 라벨 파싱/sha256 라벨 충돌/파일 읽기 실패는 기본적으로 fail-fast 한다.

## 10. Acceptance Criteria (AC)

- [x] `docs/specs/2025-12-24-dataset-global-merge-resplit.md`가 추가되어 있다.
- [x] `scripts/datasets/prepare_bristol_global_dataset.py` 실행으로 `data/processed/bristol-global-resplit-v1/`이 생성된다.
- [x] 결과 데이터셋은 `train/valid/test/Type-1..Type-7` 구조를 갖는다.
- [x] `metadata.csv`, `_PREPARE_METADATA.json`, `_DUPLICATES.json`이 생성된다.
- [x] 같은 입력/seed로 재실행 시 split 결과가 재현 가능하다.
- [x] 로그/산출물에 이미지 원문(base64/바이너리)이 포함되지 않는다.

## 11. Test Plan

- Unit:
  - 라벨 파싱/sha256 dedup/파일명 규칙 테스트
- Integration:
  - 임시 디렉터리에서 작은 더미 이미지들로 병합→dedup→재분할→출력 생성 확인
- Manual:
  - 로컬 데이터에 대해 스크립트 실행 후 샘플 수/분포 요약을 확인

## 12. 롤아웃 / 마이그레이션(선택)

- baseline 학습은 본 스펙의 출력 데이터셋을 기본 입력으로 사용한다.

## 13. 오픈 이슈 / 질문

- dHash 임계값(`--dhash-threshold`) 기본값(6)이 과도한 클러스터링을 유발하는지(라벨 충돌) 데이터 기반으로 재조정 필요
