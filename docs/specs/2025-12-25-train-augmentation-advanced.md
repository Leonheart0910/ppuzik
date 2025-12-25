# Day 6b — Advanced augmentation(MixUp/CutMix/VerticalFlip/Perspective/Elastic) 추가 + 성능 비교

- Date: 2025-12-25
- Owner: junseok
- Status: Implemented

## 1. 배경 / 문제

현재 학습 파이프라인은 `--aug-preset {none,light,baseline,strong}` 수준의 증강만 포함한다.
그러나 stool 이미지 분류에서 데이터가 작고 도메인 편향이 큰 경우,
MixUp/CutMix 같은 “샘플 혼합” 증강이나 기하학적 변형(VerticalFlip/Perspective/Elastic)이 일반화에 도움이 될 수 있다.

본 단계에서는 “안한 증강”을 구현/실험하고, **기존 베이스라인 대비 정확도(accuracy)가 얼마나 바뀌는지** 확인한다.

## 2. 목표 (Goals)

- `scripts/training/train_baseline_classifier.py`에 아래 증강을 **옵션으로 추가**한다.
  - MixUp (batch-level)
  - CutMix (batch-level)
  - RandomVerticalFlip / RandomPerspective / ElasticTransform (train transform)
- 동일한 데이터셋/백본/해상도/epoch 조건에서 ablation을 실행하고,
  베이스라인 대비 accuracy 변화(Δ)를 기록한다.

## 3. 범위 제외 (Non-goals)

- 증강 자동 탐색(AutoAugment/RandAugment) 도입
- segmentation/detection 기반 객체 크롭
- Mixed/Ungradable 8-class 학습

## 4. 전제 / 제약 (Assumptions & Constraints)

- 데이터셋: `data/processed/bristol-global-resplit-v2`
- 기본 비교 베이스라인: “현재 선택된 베이스라인 모델 설정”(320 + strong + focal/inverse) 및 기존 결과물을 기준으로 한다.
- 민감 이미지이므로:
  - 학습/리포트/로그에 이미지 원문(base64/바이너리) 저장/출력 금지
  - 파일 절대경로를 산출물에 남기지 않도록 기존 규칙 유지

## 5. 사용자 시나리오

- Happy path:
  - 개발자가 기존 베이스라인을 기준으로 MixUp/CutMix/기하학 증강을 각각 켜고 학습한다.
  - `baseline_metrics.json`에서 valid/test accuracy와 macro‑F1을 비교한다.
- Edge cases:
  - MixUp/CutMix가 켜진 상태에서 loss(focal/ce)가 깨지지 않고 학습이 진행되어야 한다.
  - 증강을 켜도 valid/test transform은 결정적으로 유지된다.

## 6. 기능 요구사항 (Functional Requirements)

### 6.1 CLI 옵션 추가

- `scripts/training/train_baseline_classifier.py`에 아래 옵션을 추가한다.
  - `--mixup-alpha` (float, default: 0.0; 0이면 비활성)
  - `--cutmix-alpha` (float, default: 0.0; 0이면 비활성)
  - `--mixing-prob` (float, default: 1.0; 활성 시 batch마다 적용 확률)
  - `--vertical-flip-p` (float, default: 0.0; 0이면 비활성)
  - `--perspective-p` (float, default: 0.0; 0이면 비활성)
  - `--elastic-p` (float, default: 0.0; 0이면 비활성)

### 6.2 구현 원칙

- MixUp/CutMix는 batch-level에서 `images`(Tensor)와 `targets`(int label)를 받아
  `(images_mixed, y_a, y_b, lam)`을 만들고,
  loss는 `lam*loss(y_a) + (1-lam)*loss(y_b)`로 계산한다.
- `RunConfig` 및 `run_metadata.json`에 위 옵션 값이 기록되어 재현 가능해야 한다.

### 6.3 실험/비교

- 최소 3개 실험을 수행한다(예):
  1) strong + MixUp
  2) strong + CutMix
  3) strong + (VerticalFlip + Perspective + Elastic 중 1~2개)
- 베이스라인 대비 valid/test accuracy(Δ)와 macro‑F1을 `final_report.md`에 추가한다.

## 7. 비기능 요구사항 (NFR)

- 성능: 소규모 데이터셋(수백 장) 기준으로 기존 학습 시간 대비 과도하게 느려지지 않도록 한다.
- 보안/프라이버시: 이미지 원문/절대경로 노출 금지.

## 8. 데이터 / 인터페이스(선택)

- 동일한 train transform에 “옵션 증강”을 추가하되,
  valid/test transform은 기존과 동일(Resize+CenterCrop+Normalize)로 고정한다.

## 9. 에러 처리 원칙

- alpha/prob 값이 범위를 벗어나면 fail-fast 한다.
- batch size가 1인 경우 MixUp/CutMix는 자동으로 비활성(또는 skip)한다.

## 10. Acceptance Criteria (AC)

- [x] `docs/specs/2025-12-25-train-augmentation-advanced.md`가 추가되어 있다.
- [x] `train_baseline_classifier.py`에 MixUp/CutMix/기하학 증강 옵션이 추가되어 있다.
- [x] `run_metadata.json`에 옵션 값이 기록된다.
- [x] 최소 3개의 ablation run이 수행되고, 베이스라인 대비 accuracy 변화가 정리된다.
- [x] pytest가 통과한다.

## 11. Test Plan

- Unit:
  - MixUp/CutMix 함수가 shape/lam 범위를 만족하는지 테스트(더미 텐서)
  - 기하학 증강 옵션이 켜져도 transform이 예외 없이 동작하는지 테스트(더미 PIL)
- Manual:
  - 학습 run을 실행하고 `baseline_metrics.json`/confusion에서 accuracy 비교

## 12. 롤아웃 / 마이그레이션(선택)

- 기본값은 모두 비활성(기존 동작 유지).

## 13. 오픈 이슈 / 질문

- stool 이미지에서 CutMix/MixUp의 “비현실성”이 calibration/일반화에 미치는 영향은 후속으로 평가 필요

## 14. 실행 결과(요약)

베이스라인(선정 모델) `20251224_globalv2_320_effnetv2_strong_focal_inv_g1p5` 기준 test acc 0.388 대비:

- MixUp(α=0.2): `data/experiments/baseline/20251225_globalv2_320_effnetv2_strong_focal_inv_g1p5_mixup0p2/baseline_metrics.json` → test acc 0.343 (Δ -0.045)
- CutMix(α=1.0): `data/experiments/baseline/20251225_globalv2_320_effnetv2_strong_focal_inv_g1p5_cutmix1p0/baseline_metrics.json` → test acc 0.343 (Δ -0.045)
- Geom(vflip/persp/elastic): `data/experiments/baseline/20251225_globalv2_320_effnetv2_strong_geom_vf0p1_p0p3_e0p1_focal_inv_g1p5/baseline_metrics.json` → test acc 0.284 (Δ -0.104)
