# Bristol 전역 데이터셋: dHash 라벨 충돌 클러스터 처리(드롭) + v2 생성

- Date: 2025-12-24
- Owner: junseok
- Status: Implemented

## 1. 배경 / 문제

`scripts/datasets/prepare_bristol_global_dataset.py`로 Roboflow + Kaggle 2종을 전역 병합 후,
`dHash` 기반 near-duplicate 클러스터링을 수행해 group 단위 split을 만든다.

하지만 실데이터에서 일부 클러스터가 **서로 다른 라벨(Type)이 섞인 채로** 묶이는 케이스가 발생한다.

- 원인 후보:
  - 실제로 거의 동일한 이미지가 서로 다른 소스에서 서로 다른 라벨로 존재(라벨 노이즈)
  - dHash 충돌/한계(서로 다른 이미지가 동일/유사 해시를 가질 수 있음)
- 영향:
  - `check_dataset_leakage.py`에서 `dhash_label_conflict_clusters > 0`로 fail-fast
  - 학습 데이터에 라벨 충돌 near-dup이 포함되어, 모델이 불필요한 노이즈를 학습할 수 있음

Baseline 학습/실험을 진행하기 전에, 라벨 충돌 클러스터를 **자동으로 분리(드롭)하거나 명확히 리포트**해야 한다.

## 2. 목표 (Goals)

- 전역 데이터셋 준비 단계에서 **라벨 충돌(dHash 클러스터 내 label set > 1)**을 탐지한다.
- 기본 실험용으로는 라벨 충돌 클러스터를 **드롭한 v2 데이터셋**을 생성할 수 있어야 한다.
- 드롭/유지/실패 정책을 CLI 옵션으로 노출한다.
- 드롭된 항목은 사람이 추후 검토할 수 있도록 **텍스트 기반 리포트(CSV/JSON)**로 남긴다.
- 민감 이미지이므로 로그/리포트에 이미지 원문(바이너리/base64)을 남기지 않는다.

## 3. 범위 제외 (Non-goals)

- 라벨 충돌 클러스터의 수동 검토/재라벨링 자동화(별도 작업)
- 임베딩(CLIP/DINOv2) 기반 near-duplicate 탐지(후속)
- Mixed/Ungradable 정책 확정(본 스펙은 7-class 유지)

## 4. 전제 / 제약 (Assumptions & Constraints)

- 입력 데이터는 로컬 `data/` 하위에 존재하며 Git에 커밋하지 않는다.
- `dHash(64-bit, hash_size=8)`와 임계값(`--dhash-threshold`)은 유지하되, 충돌 처리를 추가한다.
- 출력 데이터셋은 `train/valid/test/Type-1..Type-7/` 구조를 유지한다.

## 5. 사용자 시나리오

- Happy path:
  - 개발자가 `--label-conflict-policy drop`으로 v2 데이터셋을 생성한다.
  - 생성된 데이터셋에 대해 `check_dataset_leakage.py`가 `fail=false`로 통과한다.
  - 드롭된 클러스터 목록을 보고 추후 수동 검토(선택)를 진행할 수 있다.
- Edge cases:
  - `--label-conflict-policy fail`인 경우, 라벨 충돌 발견 즉시 실행이 실패하고 요약 리포트를 남긴다.
  - 라벨 충돌이 없으면 기존과 동일하게 전체를 사용한다.

## 6. 기능 요구사항 (Functional Requirements)

- `scripts/datasets/prepare_bristol_global_dataset.py`에 아래 CLI 옵션을 추가한다.
  - `--label-conflict-policy {fail,drop,keep}` (default: `keep`)
    - `keep`: 기존과 동일하게 포함(단, 카운트/리포트는 남김)
    - `drop`: 라벨 충돌 클러스터에 속한 모든 이미지를 출력에서 제외
    - `fail`: 라벨 충돌 클러스터가 1개라도 있으면 즉시 실패
- `drop` 또는 `keep`일 때, 아래 산출물을 생성한다.
  - `_LABEL_CONFLICTS.csv` (또는 JSON) : 클러스터별 size/labels 및 멤버(relpath/sha256/dhash/source 정보)
  - `_PREPARE_METADATA.json`에 정책/드롭 개수/충돌 클러스터 개수를 기록한다.

## 7. 비기능 요구사항 (NFR)

- 성능: 수백~천 장 규모에서 수 분 내 완료(노트북 CPU 기준)
- 보안/프라이버시:
  - stdout/stderr/리포트에 이미지 바이트, base64, EXIF 원문을 출력하지 않는다.
  - 리포트에는 dataset root 기준 상대 경로를 사용한다.
- 운영/관측성:
  - `_PREPARE_METADATA.json`에 충돌/드롭 통계를 남긴다.

## 8. 데이터 / 인터페이스(선택)

- 출력 데이터셋(v2 예시):
  - `data/processed/bristol-global-resplit-v2/`
- 충돌 리포트:
  - `data/processed/bristol-global-resplit-v2/_LABEL_CONFLICTS.csv`

## 9. 에러 처리 원칙

- 파괴적 동작(기존 out 삭제)은 `--force` 없이는 수행하지 않는다.
- 라벨 충돌 처리 정책에 따라:
  - `fail`: 즉시 실패
  - `drop/keep`: 리포트 생성 후 계속 진행

## 10. Acceptance Criteria (AC)

- [x] `docs/specs/2025-12-24-dataset-global-drop-label-conflicts.md`가 추가되어 있다.
- [x] `scripts/datasets/prepare_bristol_global_dataset.py`에 `--label-conflict-policy` 옵션이 추가되어 있다.
- [x] `--label-conflict-policy drop`으로 생성한 데이터셋에서 `check_dataset_leakage.py`가 라벨 충돌 없이 통과한다.
- [x] 라벨 충돌 클러스터가 존재할 때 `_LABEL_CONFLICTS.*` 리포트가 생성된다.
- [x] 로그/산출물에 이미지 원문(바이너리/base64)이 포함되지 않는다.

## 11. Test Plan

- Unit:
  - 라벨 충돌 클러스터 탐지/필터링 로직 테스트
- Integration:
  - 작은 더미 데이터셋(테스트에서 생성)에서 `drop/keep/fail` 동작 검증
- E2E/Manual:
  - 로컬 데이터로 v2 생성 → `check_dataset_leakage.py` 통과 확인

## 12. 롤아웃 / 마이그레이션(선택)

- 기존 `bristol-global-resplit-v1`은 변경하지 않는다.
- v2는 새 디렉터리로 생성하며, baseline 학습 시 `--data-root`로 명시 사용한다.

## 13. 오픈 이슈 / 질문

- 라벨 충돌 클러스터를 무조건 드롭하는 것이 최선인지(데이터량/노이즈 트레이드오프)
- 향후 임베딩 기반 near-duplicate 탐지 도입 시, 충돌 처리 정책을 어떻게 확장할지
