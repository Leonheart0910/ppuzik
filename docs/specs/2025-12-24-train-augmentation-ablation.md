# Day 6 — 증강(augmentation) preset 추가 + ablation 실행(224 baseline)

- Date: 2025-12-24
- Owner: junseok
- Status: Implemented

## 1. 배경 / 문제

Day 5 baseline 학습 파이프라인은 “고정된” train 증강을 사용한다.

하지만 stool 이미지 분류는 촬영 환경(조명/압축/노이즈/초점) 변화에 민감하고,
증강 강도/구성이 성능 및 calibration(후속)에도 큰 영향을 준다.

따라서 학습 스크립트에서 증강을 preset으로 제어하고,
`none/light/baseline/strong` 등 최소 ablation을 반복 가능하게 수행할 수 있어야 한다.

## 2. 목표 (Goals)

- `scripts/training/train_baseline_classifier.py`에 증강 preset 옵션을 추가한다.
- preset 별로 train transform이 달라지고, valid/test transform은 항상 동일(결정적)해야 한다.
- 실행 결과에 증강 preset 정보가 metadata로 저장되어 재현 가능해야 한다.
- “baseline 대비 strong 증강” 등 간단 ablation을 빠르게 실행할 수 있어야 한다.

## 3. 범위 제외 (Non-goals)

- 해상도/백본/동결전략/손실함수 ablation(별도 스펙)
- calibration/abstain/OOD gate(별도 스펙)
- 객체 기반 크롭/segmentation 기반 전처리(후속)

## 4. 전제 / 제약 (Assumptions & Constraints)

- 입력 데이터는 `data/processed/<dataset>/train|valid|test/Type-1..Type-7/` 구조를 따른다.
- 민감 이미지이므로:
  - stdout/stderr 및 산출물에 이미지 원문(바이너리/base64)을 저장/출력하지 않는다.
  - 샘플 저장/시각화 파일(그리드, CAM 등)은 본 스펙 범위에서 생성하지 않는다.

## 5. 사용자 시나리오

- Happy path:
  - 개발자가 `--aug-preset baseline`으로 baseline을 재현한다.
  - 개발자가 `--aug-preset none` 또는 `--aug-preset strong`으로 ablation을 실행한다.
  - 각 run 결과 디렉터리에 `run_metadata.json`에 preset이 기록된다.
- Edge cases:
  - 잘못된 preset 이름 입력 → argparse가 fail-fast
  - JPEG/노이즈 등 커스텀 transform이 PIL/텐서 타입 혼합으로 오류 → unit test로 방지

## 6. 기능 요구사항 (Functional Requirements)

- `scripts/training/train_baseline_classifier.py`
  - CLI:
    - `--aug-preset {none,light,baseline,strong}` (default: `baseline`)
  - 동작:
    - `none`: Resize+CenterCrop(+Normalize)만 사용(=train도 결정적)
    - `light`: RRC(약함) + HFlip + 약한 ColorJitter
    - `baseline`: 현재 baseline 증강(기존 동작 유지)
    - `strong`: baseline + JPEG compression + 약한 blur/noise + RandomErasing(약하게)
  - 출력:
    - `run_metadata.json`의 `config`에 `aug_preset` 포함

- `scripts/training/augmentations.py` (신규)
  - JPEG 재인코딩 기반 `RandomJPEGCompression`(확률/quality 범위)
  - Tensor 기반 `RandomGaussianNoise`(확률/σ 범위)
  - 가능한 경우 torchvision 내장 transform 활용(`GaussianBlur`, `RandomErasing`)

## 7. 비기능 요구사항 (NFR)

- 성능: 224 입력 기준으로, 강한 증강도 과도하게 느려지지 않도록(기본 확률 낮게)
- 보안/프라이버시: 이미지 원문 저장 금지(리포트에는 텍스트/숫자만)
- 재현성: preset 이름이 기록되어야 하고, seed 고정 시 실행이 재현 가능해야 한다.

## 8. 데이터 / 인터페이스(선택)

- preset 기본값:
  - `baseline`(기존과 동일)
- ablation 실행 예시:
  - `--aug-preset baseline` vs `--aug-preset strong`

## 9. 에러 처리 원칙

- 증강 transform 오류(PIL↔Tensor 타입, 범위 오류)는 단위 테스트로 사전 방지한다.
- 증강 preset이 바뀌어도 valid/test transform은 동일해야 한다.

## 10. Acceptance Criteria (AC)

- [x] `docs/specs/2025-12-24-train-augmentation-ablation.md`가 추가되어 있다.
- [x] `scripts/training/train_baseline_classifier.py`에 `--aug-preset` 옵션이 추가되어 있다.
- [x] `none/light/baseline/strong` preset으로 학습 스크립트가 실행된다.
- [x] `run_metadata.json`에 `aug_preset`이 기록된다.
- [x] 증강 transform 단위 테스트가 추가되어 있다(더미 이미지로 실행 가능).

## 11. Test Plan

- Unit:
  - 각 preset transform이 더미 PIL 이미지에 대해 예외 없이 Tensor를 생성하는지 테스트
  - 커스텀 JPEG/노이즈 transform이 shape/range를 깨지 않는지 테스트
- Integration:
  - `--epochs 1`로 `--aug-preset none`/`strong` smoke run
- Manual:
  - baseline 대비 strong에서 성능/과적합/수렴 속도 차이를 비교

## 12. 롤아웃 / 마이그레이션(선택)

- 기존 baseline 결과물은 유지한다.
- 새로운 옵션은 기본값을 `baseline`으로 둬서 기존 사용자가 깨지지 않게 한다.

## 13. 오픈 이슈 / 질문

- stool 데이터에서 `RandomErasing`이 calibration/성능에 미치는 영향(후속 평가 필요)
- JPEG/노이즈/블러의 확률/강도 기본값을 데이터 기반으로 재조정할 필요
