# ppuzik
kakao playMCP : 뿌직 - 똥으로 건강상태 체크하기

## Goal

사람의 배변(대변) **이미지**를 입력으로 받아 **Bristol Stool Scale(1~7)**로 분류하고, 일반 사용자가 이해할 수 있는 설명을 함께 제공하는 **MCP 서버**를 만든다. (기록/저장은 하지 않음)

- 프로젝트 목표/범위: `docs/PROJECT.md`

## Data (external.zip)

대용량/민감 데이터는 `data/` 아래에 두며 Git에 커밋하지 않습니다.

### 1) external.zip 위치/압축 해제

`external.zip`를 `data/` 아래에 두고(예: `data/external.zip`), 압축을 `data/external/` 아래로 풉니다.

압축 해제 후 아래 폴더들이 존재해야 합니다.

- `data/external/Bristol-Stool-Boost.v1i.folder/`
- `data/external/Bristol Stool.v2i.folder/`
- `data/external/Stool classification.v1i.folder/`

예시:

```bash
mkdir -p data/external
unzip data/external.zip -d data/external
```

> zip 안에 이미 `external/` 폴더가 포함되어 있으면 `unzip data/external.zip -d data`로 풀어서 최종 경로가 `data/external/...`가 되도록 맞춥니다.

### 2) 정제/통합 실행

```bash
python3 scripts/datasets/prepare_roboflow_bristol_datasets.py --force
```

출력:

- `data/processed/bristol-roboflow-merged/` (train/valid/test + `Type-1`~`Type-7`, `metadata.csv`)

자세한 데이터 규칙/스크립트는 `data/README.md`를 참고하세요.
