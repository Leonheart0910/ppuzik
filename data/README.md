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
