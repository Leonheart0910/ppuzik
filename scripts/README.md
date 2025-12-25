# scripts/

로컬 개발/테스트/운영 자동화 스크립트를 둡니다.

## `scripts/datasets/`

데이터(다운로드/정제/QA) 관련 스크립트입니다.

- `scripts/datasets/dataset_tools.py`: (내부) 공용 유틸/로직(해시, 클러스터링 등)
- `scripts/datasets/download_bristol_stool_dataset.py`: Kaggle Bristol Stool 이미지 데이터셋 다운로드
- `scripts/datasets/download_dmoneyballer_types.py`: Kaggle dmoneyballer/type1~6 다운로드
- `scripts/datasets/prepare_roboflow_bristol_datasets.py`: Roboflow Bristol folder-format 3종 데이터셋 정제/통합
- `scripts/datasets/prepare_bristol_global_dataset.py`: Roboflow+Kaggle 전역 병합 + dedup + 재분할 데이터셋 생성(라벨 충돌 클러스터 정책 포함)
- `scripts/datasets/build_dataset_manifest.py`: 데이터셋 manifest 생성(sha256/dHash/메타데이터)
- `scripts/datasets/check_dataset_leakage.py`: split 누수(sha256/dHash 클러스터) 점검 + 리포트 생성
- `scripts/datasets/resplit_dataset_stratified_group.py`: 중복 클러스터(group) 단위로 stratified split 재생성

## `scripts/training/`

학습/평가 관련 스크립트입니다.

- `scripts/training/metrics.py`: (내부) 지표 계산(Confusion/macro F1/balanced acc/QWK 등)
- `scripts/training/augmentations.py`: (내부) 커스텀 증강(JPEG 압축/가우시안 노이즈 등)
- `scripts/training/train_baseline_classifier.py`: Day 5 baseline(224) 학습 + 리포트 산출(`--aug-preset` 지원)
- `scripts/training/calibration.py`: (내부) temperature scaling/ECE/coverage-risk 유틸
- `scripts/training/calibrate_temperature_and_select_thresholds.py`: Day 9 캘리브레이션(T) + abstain 임계값(τ) 산출
- `scripts/training/select_ood_thresholds.py`: Day 10–11 OOD 게이트 임계값(MSP/energy) 탐색(※ OOD 이미지 폴더 필요)

## `scripts/serve/`

추론 API 실행 스크립트입니다.

- `scripts/serve/run_inference_api.py`: FastAPI(uvicorn) 기반 추론 서버 실행

## `scripts/mcp/`

MCP(Model Context Protocol) 서버 실행 스크립트입니다.

- `scripts/mcp/run_mcp_server.py`: ppuzik MCP 서버 실행(기본: stdio)
