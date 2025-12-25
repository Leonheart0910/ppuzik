# Day 5 — Baseline 학습 파이프라인(224, backbone 1~2개) + 지표/리포트 산출

- Date: 2025-12-24
- Owner: junseok
- Status: Implemented

## 1. 배경 / 문제

데이터셋 정제/중복(near-duplicate) 누수 점검/재분할까지 준비되었으나,
학습/평가를 반복 가능한 형태로 수행할 **baseline 학습 파이프라인**이 없다.

2주 플랜의 Day 5 목표는 아래를 빠르게 달성하는 것이다.

- 입력 해상도 224에서 전이학습 기반 7‑class 분류기를 학습
- backbone 1~2개로 baseline 성능을 확보
- accuracy 단일 지표가 아닌 운영 친화 지표(특히 macro F1/균형정확도/혼동행렬/ordinal 보조지표)를 리포트로 남김

## 2. 목표 (Goals)

- `train/valid/test` 폴더 구조의 ImageFolder 데이터셋을 입력으로 받아 학습/평가한다.
- 기본 입력 크기 `224`에서 baseline 학습을 수행한다.
- backbone은 최소 1개(필수) + 추가 1개(옵션)를 지원한다.
  - 1순위 후보: `convnext_tiny`(ConvNeXt‑T), `efficientnetv2_rw_s.ra2_in1k`
- 아래 산출물을 자동 생성한다.
  - best checkpoint(검증 기준)
  - `baseline_metrics.json`(valid/test)
  - confusion matrix(표 형태)
  - run metadata(파라미터/환경/seed)

## 3. 범위 제외 (Non-goals)

- 하이퍼파라미터 탐색/ablation(해상도/손실/동결전략 등) — Day 6~ 이후 스펙
- calibration/abstain/OOD gate — 후속 스펙
- Mixed/Ungradable 분리/8-class 확장 — 후속 스펙
- 모델 배포(MCP 서버) — 별도 스펙

## 4. 전제 / 제약 (Assumptions & Constraints)

- 데이터 입력은 로컬 `data/processed/<dataset>/train|valid|test/Type-1..Type-7/` 구조를 따른다.
- 민감 이미지이므로:
  - 학습/평가 로그에 이미지 원문(base64/바이너리/경로 전체)이 노출되지 않도록 한다.
  - 산출물은 기본적으로 `data/` 하위(=Git ignore)로 저장한다.
- 실행 환경은 macOS(MPS) 또는 CPU를 우선 지원한다.

## 5. 사용자 시나리오

- Happy path:
  - 개발자가 baseline 학습 스크립트를 1회 실행한다.
  - `data/experiments/baseline/<run_id>/`에 체크포인트/지표/리포트가 생성된다.
  - 같은 데이터/seed로 재실행 시 재현 가능한 결과(동일 split/유사 성능)를 얻는다.
- Edge cases:
  - 데이터셋 경로가 잘못됨 → 명확한 에러와 해결 방법 출력
  - 의존성(torch/timm) 미설치 → 설치 방법 안내
  - 클래스 디렉터리명이 예상과 다름 → fail-fast (라벨 매핑 오류 방지)

## 6. 기능 요구사항 (Functional Requirements)

- `scripts/training/train_baseline_classifier.py`를 제공한다.
  - 입력:
    - `--data-root` (default: `data/processed/bristol-global-resplit-v2`)
    - `--backbone` (예: `convnext_tiny`, `efficientnetv2_rw_s.ra2_in1k`)
    - `--img-size` (default: 224)
    - `--aug-preset` (default: `baseline`, 상세는 Day 6 증강 스펙)
  - 학습(기본 전략):
    - 전이학습(pretrained) 기반
    - label smoothing(기본 0.1) 지원
    - optimizer: AdamW
    - best checkpoint 선정 기준: valid macro F1
  - 출력(기본):
    - `data/experiments/baseline/<run_id>/baseline_metrics.json`
    - `data/experiments/baseline/<run_id>/confusion_valid.csv`, `confusion_test.csv`
    - `data/experiments/baseline/<run_id>/checkpoint_best.pt`
    - `data/experiments/baseline/<run_id>/run_metadata.json`

## 7. 비기능 요구사항 (NFR)

- 성능:
  - 224 기준, 수백 장 규모에서 “한 번의 baseline”이 과도하게 오래 걸리지 않도록 기본 epoch를 보수적으로 설정
- 보안/프라이버시:
  - stdout/stderr에 이미지 원문/EXIF 원문을 출력하지 않는다.
  - 결과물에 이미지 자체를 저장하지 않는다(heatmap/샘플 저장 금지).
- 재현성:
  - seed 고정 옵션 제공
  - 실행 파라미터/라이브러리 버전을 metadata로 저장

## 8. 데이터 / 인터페이스(선택)

- 입력 데이터셋 예시:
  - `data/processed/bristol-global-resplit-v1/`
- 라벨:
  - `Type-1..Type-7` 디렉터리를 1..7로 매핑한다.

## 9. 에러 처리 원칙

- 데이터셋 구조/라벨 매핑이 불명확하면 즉시 실패한다(조용히 진행 금지).
- 의존성 누락은 “설치 커맨드”를 포함해 안내한다.

## 10. Acceptance Criteria (AC)

- [x] `docs/specs/2025-12-24-train-baseline-224.md`가 추가되어 있다.
- [x] `scripts/training/train_baseline_classifier.py` 실행으로 학습/평가가 수행된다.
- [x] `baseline_metrics.json`에 valid/test의 macro F1, balanced acc, per-class recall, within-1 acc, MAE, QWK가 포함된다.
- [x] confusion matrix가 CSV로 저장된다.
- [x] best checkpoint가 저장된다.
- [x] 로그/산출물에 이미지 원문이 포함되지 않는다.

## 11. Test Plan

- Unit:
  - metric 계산(Confusion/macro F1/balanced acc/within‑1/MAE/QWK) 단위 테스트
- Integration:
  - (짧게) `--epochs 1` 같은 빠른 설정으로 스크립트 실행 → 산출물 생성 확인
- Manual:
  - valid/test 지표와 confusion matrix가 “인접 타입 혼동 위주”인지 sanity check

## 12. 롤아웃 / 마이그레이션(선택)

- 기존 데이터는 변경하지 않는다.
- baseline 산출물은 `data/experiments/` 하위에 누적 저장한다.

## 13. 오픈 이슈 / 질문

- baseline의 기본 epoch/학습률(너무 크면 과적합, 너무 작으면 수렴 실패)을 어떤 값으로 둘 것인가?
  - 초기안: head-only 5 epoch + full fine-tune 10 epoch(옵션), 또는 단일 stage 10~20 epoch
