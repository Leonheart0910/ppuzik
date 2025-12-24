# data/

대용량/민감 데이터(예: 이미지 데이터셋)는 이 디렉터리 아래에 둡니다.

- 기본 원칙: `data/` 아래 파일은 **Git에 커밋하지 않습니다**.
- 외부 데이터셋(원본)은 `data/external/` 아래에 둡니다.

## Bristol Stool 이미지 데이터셋 다운로드

Kaggle 데이터셋 `tomerzilbershtein/bristol-stool-categorized-photos`를 프로젝트 경로로 내려받으려면:

```bash
python scripts/datasets/download_bristol_stool_dataset.py
```

Kaggle 인증이 필요합니다(예: `~/.kaggle/kaggle.json`).

다운로드 후 주요 경로:

- `data/external/bristol-stool-categorized-photos/Training/Type 1` ~ `Type 7`
- `data/external/bristol-stool-categorized-photos/Training/Mixed` (혼합/불명확 샘플)

## Bristol Type별 데이터셋 다운로드 (dmoneyballer/type1~6)

타입별로 분리된 Kaggle 데이터셋(`dmoneyballer/type1`…`type6`)을 내려받으려면:

```bash
python scripts/datasets/download_dmoneyballer_types.py
```

다운로드 후 주요 경로:

- `data/external/dmoneyballer/type1` … `type6`

## Roboflow folder 데이터셋 정제/통합

Roboflow Universe에서 Export한 folder-format 데이터셋(예: `data/external/*.folder`)을 학습에 쓰기 좋게 정제/통합하려면:

```bash
python scripts/datasets/prepare_roboflow_bristol_datasets.py
```

기본 출력:

- `data/processed/bristol-roboflow-merged/` (train/valid/test + `Type-1`~`Type-7`, `metadata.csv`)

## Dataset QA (Manifest / Leakage / Re-split)

`sha256`만으로는 잡히지 않는 near-duplicate(재인코딩/리사이즈/부분 크롭)로 인해 train/valid/test 간 누수가 발생할 수 있습니다.
아래 스크립트로 manifest 생성 → 누수 점검 → (필요 시) 클러스터 단위 재분할을 수행합니다.

> `.parquet` 출력은 `pandas`/`pyarrow`가 필요합니다. (예: `python -m pip install pandas pyarrow`)

### 1) Manifest 생성

```bash
python scripts/datasets/build_dataset_manifest.py \
  --root data/processed/bristol-roboflow-merged \
  --out manifest_v1.parquet
```

### 2) 누수 점검(FAIL-FAST)

```bash
python scripts/datasets/check_dataset_leakage.py \
  --root data/processed/bristol-roboflow-merged \
  --manifest data/processed/bristol-roboflow-merged/manifest_v1.parquet \
  --out leakage_report_v1.json \
  --emit-csv
```

### 3) 중복 클러스터 단위 재분할(Optional)

```bash
python scripts/datasets/resplit_dataset_stratified_group.py \
  --root data/processed/bristol-roboflow-merged \
  --manifest data/processed/bristol-roboflow-merged/manifest_v1.parquet \
  --out-splits splits_v1.json \
  --materialize-out data/processed/bristol-roboflow-resplit-v1 \
  --dhash-threshold 6 \
  --seed 42 \
  --force
```

- near-duplicate 클러스터에서 라벨 충돌이 발견되면 기본 동작은 실패합니다.
- 빠르게 진행해야 하면 `--allow-label-conflicts`로 우회할 수 있습니다(권장: `leak_dhash_clusters.csv`로 수동 검토/정리 후 진행).
