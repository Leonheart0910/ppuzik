# 최종 보고서 — ppuzik Bristol Stool Scale(1~7) 이미지 분류기(프로토타입)

- Date: 2025-12-25
- Scope: “대변 사진 → Bristol Type(1~7)” 7‑class 분류 + 캘리브레이션/게이트 + 로컬 배포(MCP 연동)
- Dataset(locked split): `data/processed/bristol-global-resplit-v2/` (655 images; train 525 / valid 63 / test 67)
- Selected model(Valid macro‑F1 기준): `data/experiments/baseline/20251224_globalv2_320_effnetv2_strong_focal_inv_g1p5/`

## 1) 목표/제약(민감 이미지)

- 의료 **비진단**(non-diagnostic) 용도 전제
- 기본 동작 **무저장(in-memory)**, 로그/산출물에 이미지(base64/바이너리)·절대경로 노출 금지
- 성능 지표는 accuracy 단일 지표 금지(불균형/서열형 특성 반영)

## 2) 시도한 방법(요약)

### 2.1 데이터 수집/정제/누수 방지

- Source(5개):
  - Roboflow folder export 3종: `data/external/*.folder/` → 정제/통합(`CC BY 4.0`)
  - Kaggle 2종:
    - `tomerzilbershtein/bristol-stool-categorized-photos` (`CC0`)
    - `dmoneyballer/type1..type6` (**license unknown → 배포 전 검증 필요**)
- 전역 dedup + resplit:
  - sha256 exact dedup + dHash near-duplicate 클러스터링 기반으로 **클러스터 단위 stratified split**
  - near-duplicate 클러스터 내 **라벨 충돌은 drop 정책**
  - split 누수(sha256/dHash) 0건을 fail-fast로 확인

관련 스크립트/스펙:
- `scripts/datasets/prepare_bristol_global_dataset.py`
- `docs/specs/2025-12-24-dataset-global-drop-label-conflicts.md`

### 2.2 학습/실험(백본/해상도/손실/증강)

- Backbone:
  - `convnext_tiny`(224 baseline smoke)
  - `efficientnetv2_rw_s.ra2_in1k`(주력)
- 해상도 ablation:
  - 224 vs 320 vs 384 vs 512(512는 성능 개선 없음)
- 손실/불균형:
  - CE(+label smoothing), weighted CE(inverse), focal + inverse(γ=1.0/1.5)
- 증강:
  - preset: `--aug-preset {none,baseline,strong}` 비교
  - “추가 시도(이전 미실행)”: MixUp/CutMix, VerticalFlip/Perspective/Elastic(결과는 하단)

관련 스크립트/스펙:
- `scripts/training/train_baseline_classifier.py`
- `docs/specs/2025-12-24-train-baseline-224.md`
- `docs/specs/2025-12-24-train-augmentation-ablation.md`
- `docs/specs/2025-12-24-train-ablation-resolution-freeze.md`
- `docs/specs/2025-12-24-train-ablation-loss-imbalance.md`
- `docs/specs/2025-12-25-train-augmentation-advanced.md`

### 2.3 캘리브레이션/보류(abstain)

- Temperature scaling(valid set에서 fit)
- MSP 기반 abstain 임계값(coverage‑risk) 탐색
  - `target_risk=0.2` 조건에서 만족 가능한 τ가 없어 `msp_threshold=null` 기록(실패로 종료하지 않음)

관련 스크립트/스펙:
- `scripts/training/calibrate_temperature_and_select_thresholds.py`
- `docs/specs/2025-12-24-calibration-temperature-abstain.md`

### 2.4 품질 게이트 + OOD 게이트

- Quality gate(규칙 기반): 크기/밝기/암부·과노출/블러 지표로 `reason=quality_failure`
- OOD gate(스코어 기반): MSP + energy(`-logsumexp(logits)`) 임계값 파일 적용 시 `reason=ood`
- OOD 임계값은 “운영 입력과 유사한 OOD 세트”가 필요하므로, 현재는 **계산/적용/탐색 스크립트만 제공**

관련 스크립트/스펙:
- `src/ppuzik/quality.py`, `src/ppuzik/predictor.py`
- `scripts/training/select_ood_thresholds.py`
- `docs/specs/2025-12-24-ood-gate-quality.md`

### 2.5 로컬 배포(추론 API + MCP 서버)

- FastAPI 추론 서버: `POST /v1/classify`
- MCP tool 서버(stdio): `classify_bristol_type`
- (선택) bearer token 인증: `PPUZIK_API_TOKEN`

관련 스크립트/스펙:
- `scripts/serve/run_inference_api.py`, `src/ppuzik/api.py`
- `scripts/mcp/run_mcp_server.py`, `src/ppuzik/mcp_server.py`
- `docs/specs/2025-12-24-inference-api-mcp-server.md`

## 3) 평가지표(사용/산출)

### 3.1 분류 성능(7‑class)

- `accuracy`: 전체 정답 비율
- `macro_f1`: 클래스별 F1 평균(불균형 대응)
- `balanced_accuracy`: 클래스별 recall 평균
- `per_class_recall`: Type별 recall(극단 Type 놓침 감지)
- `within_1_accuracy`: |ŷ−y| ≤ 1이면 정답(서열형 특성 반영)
- `mae`: 평균 |ŷ−y|
- `qwk`: Quadratic Weighted Kappa(서열형 일치도)

### 3.2 캘리브레이션

- `NLL`: Negative Log Likelihood
- `ECE`: Expected Calibration Error(+ reliability bins CSV)

### 3.3 선택적 분류(Abstain)

- coverage‑risk curve(τ에 따른 선택 비율/오류율)
- τ 선택 불가 시 `msp_threshold=null`로 기록(추후 risk 목표/신호 개선 필요)

### 3.4 데이터 무결성(누수/중복)

- split 간 sha256/dHash 중복 0건(fail-fast)
- near-duplicate 클러스터 내 라벨 충돌 0건(drop 정책 적용 후)

## 4) 결과 요약

### 4.1 선택 모델(Valid macro‑F1 기준)

- `data/experiments/baseline/20251224_globalv2_320_effnetv2_strong_focal_inv_g1p5/baseline_metrics.json`
  - valid: acc 0.349, macro‑F1 0.341, balanced acc 0.390, within‑1 acc 0.619
  - test:  acc 0.388, macro‑F1 0.385, balanced acc 0.412, within‑1 acc 0.612

### 4.2 참고: test accuracy만 가장 높았던 run

- `data/experiments/baseline/20251224_globalv2_320_effnetv2_strong_bs16/baseline_metrics.json`
  - test: acc 0.403, macro‑F1 0.404 (valid는 더 낮음)

### 4.3 해상도 512 추가 실험

- `data/experiments/baseline/20251224_globalv2_512_effnetv2_strong_focal_inv_g1p5_bs4/baseline_metrics.json`
  - test: acc 0.358, macro‑F1 0.319 (320 대비 개선 없음)

### 4.4 “안한 증강” 추가 실험 결과(정확도 기준)

선정 모델 test acc 0.388 대비:

- MixUp(α=0.2): test acc 0.343 (Δ -0.045)
- CutMix(α=1.0): test acc 0.343 (Δ -0.045)
- Geom(vflip/persp/elastic): test acc 0.284 (Δ -0.104)

### 4.5 주요 실험 테이블(요약)

| run_id | img | aug | loss | weighting | mix/geom | valid acc | valid macroF1 | test acc | test macroF1 |
|---|---:|---|---|---|---|---:|---:|---:|---:|
| 20251224_globalv2_320_effnetv2_strong_focal_inv_g1p0 | 320 | strong | focal | inverse | - | 0.349 | 0.341 | 0.373 | 0.373 |
| 20251224_globalv2_320_effnetv2_strong_focal_inv_g1p5 | 320 | strong | focal | inverse | - | 0.349 | 0.341 | 0.388 | 0.385 |
| 20251225_globalv2_320_effnetv2_strong_focal_inv_g1p5_mixup0p2 | 320 | strong | focal | inverse | mixup=0.2 | 0.349 | 0.337 | 0.343 | 0.355 |
| 20251225_globalv2_320_effnetv2_strong_geom_vf0p1_p0p3_e0p1_focal_inv_g1p5 | 320 | strong | focal | inverse | vf=0.1,persp=0.3,elastic=0.1 | 0.333 | 0.332 | 0.284 | 0.255 |
| 20251224_globalv2_320_effnetv2_strong_bs16 | 320 | strong | ce | none | - | 0.333 | 0.310 | 0.403 | 0.404 |
| 20251224_globalv2_512_effnetv2_strong_focal_inv_g1p5_bs4 | 512 | strong | focal | inverse | - | 0.317 | 0.308 | 0.358 | 0.319 |
| 20251224_globalv2_320_effnetv2_strong_wce_inv | 320 | strong | ce | inverse | - | 0.317 | 0.307 | 0.343 | 0.345 |
| 20251224_globalv2_384_effnetv2_strong_bs8 | 384 | strong | ce | none | - | 0.317 | 0.291 | 0.358 | 0.340 |
| 20251224_globalv2_224_effnetv2_rw_s_aug_strong | 224 | strong | ce | none | - | 0.270 | 0.272 | 0.284 | 0.252 |
| 20251225_globalv2_320_effnetv2_strong_focal_inv_g1p5_cutmix1p0 | 320 | strong | focal | inverse | cutmix=1.0 | 0.270 | 0.271 | 0.343 | 0.346 |
| 20251224_globalv2_224_effnetv2_rw_s_aug_baseline | 224 | baseline | ce | none | - | 0.270 | 0.249 | 0.284 | 0.212 |
| 20251224_globalv2_224_effnetv2_strong_freeze3_lr1e-3_1e-4 | 224 | strong | ce | none | - | 0.270 | 0.234 | 0.313 | 0.256 |
| 20251224_globalv2_224_effnetv2_rw_s_aug_none | 224 | none | ce | none | - | 0.222 | 0.234 | 0.403 | 0.342 |
| 20251224_globalv2_224_convnext_tiny | 224 | - | ce | none | - | 0.206 | 0.082 | 0.299 | 0.123 |

## 5) 캘리브레이션 결과(temperature scaling)

- `data/experiments/calibration/20251224_calib_globalv2_320_effnetv2_focal_inv_g1p5/thresholds.json`
  - temperature `T ≈ 3.5357`
  - valid: NLL 2.338 → 1.840, ECE 0.261 → 0.109
  - test:  NLL 1.902 → 1.719, ECE 0.199 → 0.153
  - abstain τ 선택: `msp_threshold=null` (target_risk=0.2 조건 만족 불가)

## 6) 배포/연동(로컬)

### 6.1 Inference HTTP API (FastAPI)

```bash
python3 scripts/serve/run_inference_api.py \
  --checkpoint data/experiments/baseline/20251224_globalv2_320_effnetv2_strong_focal_inv_g1p5/checkpoint_best.pt \
  --thresholds data/experiments/calibration/20251224_calib_globalv2_320_effnetv2_focal_inv_g1p5/thresholds.json
```

### 6.2 MCP server (stdio)

```bash
python3 scripts/mcp/run_mcp_server.py \
  --checkpoint data/experiments/baseline/20251224_globalv2_320_effnetv2_strong_focal_inv_g1p5/checkpoint_best.pt \
  --thresholds data/experiments/calibration/20251224_calib_globalv2_320_effnetv2_focal_inv_g1p5/thresholds.json
```

## 7) 결론(Go/No‑Go)

- **Prototype Go**: 로컬/비진단/무저장 조건에서 실험 및 MCP 연동까지는 가능
- **User-facing No‑Go**: 데이터 규모/라벨 노이즈/도메인 시프트 대응 및 OOD 임계값 튜닝(실 OOD 세트) 전까지는 오탐/과신 리스크가 큼

## 8) 다음 단계(점수/안전 개선)

- 운영 입력을 대표하는 OOD 세트 구축 → `scripts/training/select_ood_thresholds.py`로 임계값 확정
- 오염 데이터(차트/스크린샷/워터마크) 정리 + source‑heldout external test 강화
- Mixed/Ungradable 버킷/8‑class 또는 open-set 설계
- ordinal loss/모델(예: CORAL류) + calibration/abstain 신호(MSP 외) 재탐색
