# scripts/

로컬 개발/테스트/운영 자동화 스크립트를 둡니다.

## `scripts/datasets/`

데이터(다운로드/정제/QA) 관련 스크립트입니다.

- `scripts/datasets/dataset_tools.py`: (내부) 공용 유틸/로직(해시, 클러스터링 등)
- `scripts/datasets/download_bristol_stool_dataset.py`: Kaggle Bristol Stool 이미지 데이터셋 다운로드
- `scripts/datasets/download_dmoneyballer_types.py`: Kaggle dmoneyballer/type1~6 다운로드
- `scripts/datasets/prepare_roboflow_bristol_datasets.py`: Roboflow Bristol folder-format 3종 데이터셋 정제/통합
- `scripts/datasets/build_dataset_manifest.py`: 데이터셋 manifest 생성(sha256/dHash/메타데이터)
- `scripts/datasets/check_dataset_leakage.py`: split 누수(sha256/dHash 클러스터) 점검 + 리포트 생성
- `scripts/datasets/resplit_dataset_stratified_group.py`: 중복 클러스터(group) 단위로 stratified split 재생성
