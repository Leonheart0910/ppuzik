# MODEL CARD — ppuzik Bristol 7‑class classifier (prototype)

## Summary

이 모델은 **대변 사진(민감 이미지)**을 입력으로 받아 **Bristol Stool Scale Type(1~7)**을 예측하는 7‑class 이미지 분류기 프로토타입입니다.
의료 **비진단** 용도로만 사용해야 하며, 운영 시에는 **무저장**/최소 로그 원칙을 따릅니다.

## Intended Use

- 개인용/연구용 “형태 기반” 분류 보조(비진단)
- 로컬 환경에서의 실험/프로토타이핑

## Out of Scope / Prohibited Use

- 의료적 진단/치료 판단, 응급 여부 판단
- 개인 건강정보 저장/기록/재학습(명시적 동의/정책 없이)

## Model Details

- Task: 7‑class image classification (Type‑1..Type‑7)
- Backbone: `efficientnetv2_rw_s.ra2_in1k` (timm)
- Input: center crop, `img_size=320`, ImageNet mean/std 정규화
- Output: softmax 확률(7‑dim) + `pred_type`(1..7) 또는 abstain(사유 포함)

## Data

- Processed dataset: `data/processed/bristol-global-resplit-v2/`
  - total 655 (train 525 / valid 63 / test 67)
  - global sha256 + dHash near-dup 클러스터 기반 dedup/resplit
  - near-duplicate 클러스터 내 라벨 충돌은 `drop` 정책으로 제거
- Sources (요약):
  - Roboflow folder-format 3종 (`License: CC BY 4.0`)
  - Kaggle `tomerzilbershtein/bristol-stool-categorized-photos` (`CC0`)
  - Kaggle `dmoneyballer/type1..type6` (**license unknown → 배포/재사용 전 검증 필요**)

자세한 라이선스/주의사항은 `DATA_LICENSES.md`를 참고하세요.

## Training / Evaluation Snapshot

선정 모델(Valid macro‑F1 기준):

- Checkpoint run id: `20251224_globalv2_320_effnetv2_strong_focal_inv_g1p5`
- Valid: acc 0.349, macro‑F1 0.341, balanced acc 0.390, within‑1 acc 0.619
- Test:  acc 0.388, macro‑F1 0.385, balanced acc 0.412, within‑1 acc 0.612

참고: 해상도는 “높을수록 항상 좋지 않음”이 확인되었습니다(예: 512 테스트 macro‑F1 0.319).

## Calibration / Abstain

- Temperature scaling (valid fit): `T ≈ 3.5357`
  - valid ECE 0.261 → 0.109
  - test  ECE 0.199 → 0.153
- MSP 기반 abstain 임계값(coverage‑risk)은 `target_risk=0.2`에서 **선택 불가**로 기록되어 `msp_threshold=null`입니다.

## Safety / Privacy

- 기본 정책: **무저장(in-memory) 추론**, 로그에 이미지(base64/바이너리) 및 절대경로를 남기지 않도록 설계
- Quality gate: 너무 작음/어두움/과노출/흐림 입력은 `reason=quality_failure`로 반환
- OOD gate: MSP/energy 임계값 파일이 주어지면 `reason=ood`로 abstain 가능(운영 환경 OOD 데이터로 재조정 권장)

## Limitations

- 데이터 규모/라벨 애매 구간(Type 3/4/5/6)로 인해 성능 한계가 큼
- 도메인 시프트(촬영 환경/배경/UI 스크린샷 등)에 취약할 수 있음
- OOD 데이터셋 기반 임계값 튜닝이 아직 완료되지 않음
