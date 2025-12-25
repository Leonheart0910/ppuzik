# Day 8 — Loss/불균형 처리 ablation (macro F1/recall 개선)

- Date: 2025-12-24
- Owner: junseok
- Status: Implemented

## 1. 배경 / 문제

전역 dedup + 재분할된 데이터셋(`bristol-global-resplit-v2`)로 baseline 학습이 가능해졌고,
해상도(예: 320)에서 점수가 개선되는 것도 확인했다.

다만 클래스 분포가 균등하지 않고(Type-1/7이 상대적으로 적음),
현재 학습은 기본 CrossEntropy(라벨 스무딩)로만 진행되어 **macro F1/per-class recall**이 낮게 나올 수 있다.

따라서 Day 8 목표대로 loss/불균형 처리 방식을 바꿔 ablation 하며 점수를 올린다.

## 2. 목표 (Goals)

- `scripts/training/train_baseline_classifier.py`에서 loss 및 클래스 불균형 처리를 선택 가능하게 한다.
- valid macro F1 및 per-class recall(특히 Type-1/7)을 개선하는 설정을 찾는다.
- 모든 설정은 run metadata에 기록되어 재현 가능해야 한다.

## 3. 범위 제외 (Non-goals)

- Ordinal regression(CORAL/회귀+rounding) 정식 도입(후속 스펙 가능)
- calibration/abstain/OOD gate

## 4. 전제 / 제약 (Assumptions & Constraints)

- 라벨은 `Type-1..Type-7`의 7‑class 분류를 유지한다.
- 민감 이미지이므로 이미지 원문 저장/출력 금지.

## 5. 사용자 시나리오

- Happy path:
  - 개발자가 `--class-weighting inverse` 또는 `--loss focal`로 ablation을 실행한다.
  - valid 기준으로 best checkpoint를 고르고 test를 확인한다.
- Edge cases:
  - 특정 클래스 샘플 수가 0인 경우(극단) → 가중치 계산이 폭주하지 않도록 안전장치
  - WeightedRandomSampler 사용 시 epoch 당 샘플 수가 바뀌어 학습 불안정 → 옵션/가이드 제공

## 6. 기능 요구사항 (Functional Requirements)

- `scripts/training/train_baseline_classifier.py`
  - CLI:
    - `--loss {ce,focal}` (default: `ce`)
    - `--class-weighting {none,inverse}` (default: `none`)
    - `--focal-gamma <float>` (default: 1.5, focal에서만 사용)
  - 동작:
    - `class-weighting=inverse`이면 train split의 클래스 카운트로 weight 텐서를 계산해 loss에 반영한다.
    - `loss=focal`이면 focal loss를 사용한다(필요 시 class weight를 alpha로 사용).
  - 출력:
    - `run_metadata.json` / `baseline_metrics.json`에 loss/weighting 설정이 포함된다.

## 7. 비기능 요구사항 (NFR)

- 재현성: 동일 seed/파라미터에서 동작이 재현 가능해야 한다.
- 안전성: 클래스 카운트 0/극단값에 대한 방어 로직이 있어야 한다.

## 8. 데이터 / 인터페이스(선택)

- 권장 baseline 세팅:
  - backbone: `efficientnetv2_rw_s.ra2_in1k`
  - img_size: 320
  - aug_preset: strong

## 9. 에러 처리 원칙

- 알 수 없는 loss/weighting 값은 argparse에서 차단.
- class weight 계산 실패(0 class) 시 fail-fast 또는 해당 설정을 거부.

## 10. Acceptance Criteria (AC)

- [x] `docs/specs/2025-12-24-train-ablation-loss-imbalance.md`가 추가되어 있다.
- [x] `train_baseline_classifier.py`에 `--loss`, `--class-weighting`, `--focal-gamma`가 추가되어 있다.
- [x] `ce/weighted ce/focal` ablation을 최소 2개 run 이상 수행 가능하다.
- [x] run metadata에 설정이 기록된다.

## 11. Test Plan

- Unit:
  - class weight 계산(정규화/0 방어) 테스트
  - focal loss forward/backward 스모크 테스트
- Integration:
  - `--epochs 1`로 `--loss focal --class-weighting inverse` 스모크 run

## 12. 롤아웃 / 마이그레이션(선택)

- 기존 사용자 설정(`--loss ce --class-weighting none`)은 그대로 동작해야 한다.

## 13. 오픈 이슈 / 질문

- focal gamma 기본값(1~2 범위) 최적값
- inverse weight만으로 충분한지, sampler(oversampling)가 필요한지
