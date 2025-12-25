# Day 10–11 — OOD/부적절 입력 게이트 + 품질 필터(quality gate)

- Date: 2025-12-24
- Owner: junseok
- Status: Implemented

## 1. 배경 / 문제

현재 7‑class Bristol 분류기는 “대변 사진이 아닌 입력”에서도 1~7 중 하나를 자신만만하게 낼 수 있다.
운영에서 가장 흔한 실패는 아래다.

- 비대변 이미지(변기 물, 욕실 바닥, 휴지, 스크린샷/차트/일러스트 등)에도 강제 분류
- 너무 어두움/흐림/과노출 등으로 grading 불가능한 입력에도 강제 분류

따라서 Day 10–11 단계로 **1) 품질 필터**와 **2) OOD/부적절 입력 게이트**를 추가해
“억지 분류”를 줄이고, 필요한 경우 “보류/재촬영”으로 안내할 수 있어야 한다.

## 2. 목표 (Goals)

- 추론 경로에 아래 2단계 게이트를 추가한다.
  1) 1차 품질 필터(규칙 기반): 해상도/밝기/블러 등
  2) 2차 OOD 게이트(스코어 기반): MSP + energy score
- 게이트 결과는 이유(reason)와 함께 구조화된 출력으로 반환한다.
- 민감 이미지이므로 로그/산출물에 이미지 원문(base64/바이너리) 및 파일 절대경로를 남기지 않는다.

## 3. 범위 제외 (Non-goals)

- stool vs non-stool 이진 분류기 학습(후속: OOD 데이터셋 준비 후)
- 텍스트 검출 기반 스크린샷/워터마크 탐지(후속)
- Mixed/Ungradable 8-class 학습(후속)

## 4. 전제 / 제약 (Assumptions & Constraints)

- 모델은 `checkpoint_best.pt`(timm backbone + state_dict) 형태로 로드한다.
- OOD threshold는 “운영 환경에 맞는” OOD 데이터가 필요하므로,
  초기 구현은 스코어 계산 및 threshold 파일 적용/평가까지 제공하고,
  threshold 값 자체는 실데이터로 재조정 가능해야 한다.

## 5. 사용자 시나리오

- Happy path:
  - 사용자가 정상 대변 사진을 입력 → 품질 통과 + OOD 통과 + (필요 시) low-confidence abstain → 최종 Type 또는 abstain 반환
  - 사용자가 너무 흐린 사진을 입력 → 품질 실패로 `reason=quality_failure` + 재촬영 안내
  - 사용자가 비대변 이미지를 입력 → OOD 게이트로 `reason=ood` + 재입력 안내
- Edge cases:
  - 작은 이미지/잘못된 포맷 → fail-fast(명확한 에러)
  - threshold 파일이 없거나 일부 키가 누락 → 안전한 기본값으로 동작(가능하면 abstain 쪽으로)

## 6. 기능 요구사항 (Functional Requirements)

### 6.1 품질 필터(quality gate)

- 입력 이미지에서 아래 지표를 계산한다(예시):
  - `min_size`: 최소 한 변이 N 픽셀 이상인지
  - `brightness`: 평균 밝기(0~1)
  - `saturation_low/high`: 0 또는 1 근처 픽셀 비율(과노출/암부 손실)
  - `blur_score`: Laplacian variance 등 간단한 blur 지표
- 임계값을 설정하고, 실패 시 `reason=quality_failure`로 반환한다.
- 실패 사유는 배열로 제공한다(예: `["too_dark", "too_blurry"]`).

### 6.2 OOD 스코어

- 분류 모델 logits로부터 아래 스코어를 계산한다.
  - `msp`: max softmax probability (temperature 적용 후 확률 기준)
  - `energy`: `-logsumexp(logits)` (temperature 미적용 logits 기준)
- OOD 판정 로직은 구성 파일(예: `ood_thresholds.json`)로 제어한다.
  - 예: `msp < tau_msp_ood` 또는 `energy > tau_energy`면 OOD 처리

### 6.3 threshold/리포트 산출 스크립트(선택적)

- OOD 이미지 폴더를 입력으로 받아(ID valid vs OOD) 스코어 분포를 비교하고,
  목표 ID coverage / OOD reject를 만족하는 임계값을 탐색해 `ood_thresholds.json`을 생성한다.

## 7. 비기능 요구사항 (NFR)

- 성능: 스코어/품질 계산은 추론 지연을 과도하게 늘리지 않는다.
- 보안/프라이버시:
  - 이미지 원문 저장 금지
  - 로그에 base64/절대경로 출력 금지
- 재현성: threshold 파일과 버전 정보를 출력에 포함한다.

## 8. 데이터 / 인터페이스(선택)

- threshold 파일 예시:
  - `thresholds.json`(temperature + low-confidence abstain)
  - `ood_thresholds.json`(OOD 게이트)

## 9. 에러 처리 원칙

- 입력 포맷/디코딩 실패는 명확한 에러로 실패한다.
- threshold가 없는 경우 기본값은 “더 보수적으로(abstain/OOD 쪽)” 동작한다.

## 10. Acceptance Criteria (AC)

- [x] `docs/specs/2025-12-24-ood-gate-quality.md`가 추가되어 있다.
- [x] 품질 필터가 구현되어 `quality_failure`를 반환할 수 있다.
- [x] `msp/energy` 스코어 계산 및 threshold 적용이 가능하다.
- [x] OOD/부적절 입력에서 `reason=ood`로 abstain 가능하다.
- [x] pytest가 통과한다.

## 11. Test Plan

- Unit:
  - 더미 이미지로 brightness/blur 계산 스모크 테스트
  - energy/msp 계산 및 threshold 로직 테스트
- Integration:
  - API/MCP 경로에서 base64 더미 이미지 입력 시 JSON 출력 스키마 확인(이미지 저장 없이)

## 12. 롤아웃 / 마이그레이션(선택)

- Day 12–13 추론 API 및 MCP 서버에 동일한 게이트 로직을 연결한다.

## 13. 오픈 이슈 / 질문

- 현실적인 OOD 데이터셋(욕실/변기/휴지/차트/스크린샷)을 어떻게 구성할지(라이선스/프라이버시 포함)
- energy/msp 조합 규칙 및 임계값 선택 기준(coverage vs safety)
