# Day 9 — Temperature scaling(캘리브레이션) + Abstain 임계값(coverage-risk) 산출

- Date: 2025-12-24
- Owner: junseok
- Status: Implemented

## 1. 배경 / 문제

학습된 7‑class 분류기는 softmax 확률을 출력하지만, 일반적으로 **확률이 잘못 보정(calibration)되는 문제**가 있다.
또한 운영에서는 “확신이 낮을 때는 1~7 중 하나를 억지로 내지 말고 보류(abstain)”하는 정책이 필요하다.

Day 9 목표는 아래 2가지를 **valid set 기준으로 고정**하고, test에서는 “고정된 파라미터”로만 평가하는 것이다.

1) temperature scaling으로 확률을 보정
2) max softmax prob(MSP) 기반 abstain 임계값(τ)을 coverage‑risk 곡선으로 선택

## 2. 목표 (Goals)

- best checkpoint(`checkpoint_best.pt`)를 입력으로 받아:
  - valid set에서 temperature scaling 파라미터 `T`를 학습(fit)한다.
  - valid set에서 coverage‑risk 곡선을 계산하고, 목표 risk(=error rate) 기준으로 abstain 임계값 `τ_msp`를 선택한다.
- 산출물:
  - `temperature.json` 또는 `thresholds.json`(T 및 τ, 선택 근거 포함)
  - `calibration_report.md`(valid/test에서 NLL/ECE 등 요약, coverage‑risk 요약)
  - (선택) `coverage_risk.csv`, `reliability_bins.csv`
- 민감 이미지이므로:
  - 로그/리포트/산출물에 이미지 원문(바이너리/base64) 및 파일 절대경로를 남기지 않는다.

## 3. 범위 제외 (Non-goals)

- OOD/부적절 입력 게이트(별도 Day 10–11)
- entropy 기반 abstain / energy 기반 스코어(후속 가능)
- 모델/데이터 재학습(본 스펙은 “학습된 체크포인트의 보정/임계값 선택”)

## 4. 전제 / 제약 (Assumptions & Constraints)

- 입력 데이터는 `data/processed/<dataset>/train|valid|test/Type-1..Type-7/` 구조를 따른다.
- checkpoint는 `scripts/training/train_baseline_classifier.py`가 만든 포맷(`model_state_dict`, `config`, `classes`)을 따른다.
- temperature fit과 τ 선택은 **valid set에서만** 수행한다.
- test는 fit 결과(T, τ)를 고정 적용해 평가만 수행한다.

## 5. 사용자 시나리오

- Happy path:
  - 개발자가 `calibrate_temperature_and_select_thresholds.py`를 실행한다.
  - 결과로 `T`와 `τ_msp`가 저장되고, 보고서가 생성된다.
- Edge cases:
  - checkpoint 경로가 잘못됨 → fail-fast + 해결 안내
  - backbone 이름이 pretrained 미지원이거나 생성 실패 → fail-fast (checkpoint config를 점검하도록 안내)
  - valid set이 너무 작아 τ 선택이 불안정 → coverage‑risk 표/경고를 리포트에 포함

## 6. 기능 요구사항 (Functional Requirements)

- `scripts/training/calibration.py` (신규, 내부 모듈)
  - `fit_temperature(logits, targets) -> float`
  - `apply_temperature(logits, T) -> logits_T`
  - `expected_calibration_error(probs, targets, n_bins) -> (ece, bin_rows)`
  - `coverage_risk_curve(conf, correct, taus) -> rows`
  - `select_tau_for_max_coverage(rows, target_risk) -> selection`

- `scripts/training/calibrate_temperature_and_select_thresholds.py` (신규, 실행 스크립트)
  - 입력:
    - `--data-root` (dataset root)
    - `--checkpoint` (checkpoint_best.pt)
    - `--out-dir` (default: `data/experiments/calibration/<run_id>/`)
    - `--device {auto,cpu,mps,cuda}` (default: auto)
    - `--batch-size` (default: 32; 해상도에 따라 조정 가능)
    - `--n-bins` (default: 15)
    - `--target-risk` (default: 0.2; 선택적 분류 error 상한)
  - 처리:
    - valid/test의 logits/targets를 수집한다.
    - valid에서 T를 fit하고, valid/test에 적용해 NLL/ECE를 계산한다.
    - valid에서 MSP 기반 coverage‑risk 곡선을 만들고, target‑risk 만족하는 τ 중 coverage가 최대인 τ를 선택한다.
      - target‑risk를 만족하는 τ가 없으면 `msp_threshold=null`로 기록하고, coverage‑risk 표를 함께 남긴다(실행은 실패시키지 않음).
  - 출력:
    - `thresholds.json`(예: `{temperature, msp_threshold, target_risk, coverage_valid, risk_valid, ...}`)
    - `calibration_report.md`
    - `coverage_risk.csv`, `reliability_bins_valid.csv`, `reliability_bins_test.csv`(선택)

## 7. 비기능 요구사항 (NFR)

- 성능: valid/test 합쳐 수백 장 규모에서 수 분 내 완료
- 보안/프라이버시:
  - stdout/stderr 및 산출물에 이미지 원문/EXIF 원문/절대경로를 출력하지 않는다.
- 재현성:
  - 산출물에 입력 checkpoint/run_id, 코드/라이브러리 버전, 파라미터(n_bins/target_risk)를 기록한다.

## 8. 데이터 / 인터페이스(선택)

- 권장 실행 예:
  - `--data-root data/processed/bristol-global-resplit-v2`
  - `--checkpoint data/experiments/baseline/<run_id>/checkpoint_best.pt`

## 9. 에러 처리 원칙

- fit 단계는 valid로만 수행한다(누수 방지).
- invalid input(없는 파일/잘못된 클래스 구조)은 즉시 실패한다.

## 10. Acceptance Criteria (AC)

- [x] `docs/specs/2025-12-24-calibration-temperature-abstain.md`가 추가되어 있다.
- [x] `scripts/training/calibrate_temperature_and_select_thresholds.py` 실행으로 `thresholds.json`과 `calibration_report.md`가 생성된다.
- [x] temperature(T)는 valid NLL을 감소시키거나(또는 동일)하도록 fit된다.
- [x] τ 선택은 coverage‑risk 곡선에 기반하며, target risk를 만족하는 τ를 선택한다(없으면 `null`로 기록).
- [x] 산출물에 이미지 원문/절대경로가 포함되지 않는다.

## 11. Test Plan

- Unit:
  - temperature fit이 NLL을 감소시키는지(합성 logits) 테스트
  - ECE 계산 및 coverage‑risk 선택 로직 테스트
- Integration:
  - 작은 더미 이미지셋(테스트에서 생성)로 end-to-end 실행 스모크(옵션)
- Manual:
  - 실제 run에서 valid/test ECE/NLL 변화와 coverage‑risk 곡선을 확인

## 12. 롤아웃 / 마이그레이션(선택)

- 추론 서버/MCP 단계에서 `thresholds.json`을 로드해 동일한 T/τ를 적용한다(후속 스펙).

## 13. 오픈 이슈 / 질문

- target risk 기본값(예: 0.1/0.2/0.3)을 제품 요구에 맞춰 조정 필요
- MSP 외 entropy 기반 τ도 함께 제공할지(후속)
