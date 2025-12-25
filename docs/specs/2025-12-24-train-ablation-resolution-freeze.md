# Day 6–7 — 해상도/백본/동결(freeze) 스케줄 ablation (score 개선)

- Date: 2025-12-24
- Owner: junseok
- Status: Implemented

## 1. 배경 / 문제

Day 5 baseline(224) 학습 파이프라인 및 Day 6 증강 preset이 준비되었지만,
현재 설정은 “단일 stage(전체 미세조정)”에 가까워 소량 데이터에서 **빠른 과적합**이 발생할 수 있다.

또한 Bristol 타입 경계(Type 2/3/4/5/6)는 미세한 표면 텍스처/분절 구조가 중요할 수 있어,
입력 해상도(224 vs 320/384) 및 백본 선택이 성능에 큰 영향을 줄 수 있다.

따라서 2주 플랜의 Day 6–7 목표에 맞춰 아래 3가지를 ablation 한다.

1) 입력 해상도
2) backbone
3) 동결(freeze) 스케줄(소량 데이터 대응)

## 2. 목표 (Goals)

- `scripts/training/train_baseline_classifier.py`에 **freeze 스케줄 옵션**을 추가한다.
- 해상도/백본/freeze 설정을 바꿔도 동일 포맷의 산출물을 남겨 비교 가능해야 한다.
- 최소 1개 이상의 조합에서 baseline 대비(valid macro F1 기준) 개선을 확인한다.

## 3. 범위 제외 (Non-goals)

- loss/불균형/ordinal 회귀(CORAL 등) — Day 8 스펙으로 분리
- calibration/abstain/OOD gate — Day 9~ 이후 스펙
- external test/source-holdout 설계 고도화 — 후속

## 4. 전제 / 제약 (Assumptions & Constraints)

- 데이터는 `data/processed/bristol-global-resplit-v2/`(전역 dedup + 라벨 충돌 클러스터 드롭) 사용을 권장한다.
- 민감 이미지이므로:
  - 로그/산출물에 이미지 원문 저장/출력 금지
  - 비교 리포트는 숫자/텍스트만
- macOS(MPS) 또는 CPU에서 재현 가능해야 한다.

## 5. 사용자 시나리오

- Happy path:
  - 개발자가 `--img-size 224`/`320` + `--backbone` + `--freeze-backbone-epochs` 조합으로 여러 run을 수행한다.
  - 각 run은 `data/experiments/baseline/<run_id>/baseline_metrics.json`을 남긴다.
  - 개발자가 valid macro F1 기준으로 후보를 고른다.
- Edge cases:
  - backbone이 pretrained 가중치를 지원하지 않음 → 명확한 에러와 대안 안내
  - 해상도 증가로 OOM → batch size 조정 안내

## 6. 기능 요구사항 (Functional Requirements)

### 6.1 Freeze 스케줄(2-stage)

- `scripts/training/train_baseline_classifier.py`
  - CLI:
    - `--freeze-backbone-epochs <int>` (default: 0)
      - 0이면 기존처럼 전체 학습
      - N>0이면 처음 N epoch 동안 backbone(=head 제외)을 고정하고 head만 학습
    - `--lr-head <float>` (default: 기존 `--lr` 값을 head lr로 사용)
    - `--lr-backbone <float>` (default: `lr_head * 0.1`)
    - `--freeze-bn-running-stats` (default: false)
  - 동작:
    - optimizer는 head/backbone param-group을 나눠 서로 다른 lr을 적용한다.
    - `--freeze-backbone-epochs` 동안 backbone 파라미터는 `requires_grad=False`로 고정한다.

### 6.2 Ablation 실행 가이드(문서/리포트)

- 최소 ablation 조합(예시):
  - backbone: `efficientnetv2_rw_s.ra2_in1k` (필수), `convnext_tiny`(옵션)
  - img_size: `224` vs `320`
  - freeze: `0` vs `3`(또는 `5`)
- 결과 비교는 valid macro F1를 우선 기준으로 하고,
  - 보조로 balanced acc, per-class recall, within-1 accuracy를 함께 본다.

## 7. 비기능 요구사항 (NFR)

- 성능: 224 기준 baseline 1회가 노트북에서 합리적인 시간 내 완료
- 보안/프라이버시: 이미지 원문 저장/출력 금지
- 재현성: run metadata에 img_size/backbone/freeze/lr 파라미터 기록

## 8. 데이터 / 인터페이스(선택)

- 권장 입력:
  - `data/processed/bristol-global-resplit-v2/`
- 출력:
  - `data/experiments/baseline/<run_id>/...`

## 9. 에러 처리 원칙

- pretrained weight 미지원 backbone은 fail-fast 하되, `timm.list_models(pretrained=True)` 힌트를 제공한다.
- OOM은 사용자에게 batch size 낮추라고 안내한다.

## 10. Acceptance Criteria (AC)

- [x] `docs/specs/2025-12-24-train-ablation-resolution-freeze.md`가 추가되어 있다.
- [x] `train_baseline_classifier.py`에 `--freeze-backbone-epochs`, `--lr-head`, `--lr-backbone`, `--freeze-bn-running-stats`가 추가되어 있다.
- [x] 224/320 해상도 ablation을 최소 2개 run 이상 수행할 수 있다.
- [x] `run_metadata.json`에 freeze/lr 설정이 기록된다.

## 11. Test Plan

- Unit:
  - head/backbone param-group 분리 로직 테스트(간단 스모크)
- Integration:
  - `--epochs 1` + `--freeze-backbone-epochs 1`로 스크립트 실행(산출물 생성)
- Manual:
  - valid macro F1 기준으로 개선 조합 선택

## 12. 롤아웃 / 마이그레이션(선택)

- 기존 baseline 사용자는 `--freeze-backbone-epochs 0`(기본값)로 동일 동작 유지

## 13. 오픈 이슈 / 질문

- 어떤 freeze epoch(N)가 최적인지(데이터 크기/백본에 따라 달라서 ablation 필요)
- BatchNorm running stat freeze가 stool 데이터에서 실제로 도움이 되는지(효율넷에서 특히)
