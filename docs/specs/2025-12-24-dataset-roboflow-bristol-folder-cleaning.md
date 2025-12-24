# Roboflow Bristol folder 데이터셋 정제/통합

- Date: 2025-12-24
- Owner: junseok
- Status: Implemented

## 1. 배경 / 문제

`data/external/`에 Roboflow Universe에서 내려받은(Export) Bristol Stool 이미지 분류 데이터셋 3종이 추가되었다.

- `data/external/Bristol Stool.v2i.folder/`
- `data/external/Bristol-Stool-Boost.v1i.folder/`
- `data/external/Stool classification.v1i.folder/`

각 데이터셋은 `train/valid/test` + 클래스별 폴더 구조(폴더 라벨)로 제공되지만,
클래스 폴더명이 데이터셋마다 상이(`Type 1` vs `Type-1`)하고, 일부 데이터셋은 `Mixed` 클래스가 포함되어 있다.

또한 **서로 다른 데이터셋 간 동일 이미지(중복)**가 존재하여, 단순 병합 시 train/valid/test 간 데이터 누수(leakage)가 발생할 수 있다.

따라서 학습/평가에 사용하기 전에 “정제(라벨 표준화/중복 처리/메타데이터 생성)”된 형태로 준비할 필요가 있다.

## 2. 목표 (Goals)

- Roboflow folder-format 3종 데이터셋을 입력으로 받아, **표준 라벨명**으로 정제한다.
- 여러 데이터셋을 함께 사용할 수 있도록, **중복 이미지(sha256 기준) 처리** 및 **split 충돌 방지** 정책을 제공한다.
- 결과를 `data/processed/` 하위에 **재현 가능하게 생성**하고, 최소 메타데이터(소스/라벨/split/해시)를 남긴다.

## 3. 범위 제외 (Non-goals)

- 라벨 품질 검수/재라벨링.
- 이미지 품질 개선(크롭/노이즈 제거) 및 데이터 증강.
- 모델 학습 파이프라인/성능 최적화.

## 4. 전제 / 제약 (Assumptions & Constraints)

- 입력 데이터는 로컬에 이미 존재한다(`data/external/...`).
- 데이터는 민감할 수 있으므로, Git에 커밋하지 않고 로컬에서만 사용한다.
- 라이선스/출처(특히 Roboflow Universe 링크, CC BY 4.0)를 보존한다.

## 5. 사용자 시나리오

- Happy path:
  - 개발자가 정제 스크립트를 실행한다.
  - `data/processed/bristol-roboflow-merged/` 아래에 `train/valid/test/Type-1..7` 구조로 정제된 데이터가 생성된다.
  - `metadata.csv`로 각 파일의 `source_dataset`, `source_path`, `label`, `split`, `sha256`를 확인할 수 있다.
- Edge cases:
  - `Mixed`가 포함된 데이터셋이 있다 → 기본은 제외, 옵션으로 포함 가능.
  - 서로 다른 데이터셋에 동일 이미지가 있다 → 중복 제거 + split 충돌 정책으로 누수 방지.
  - 출력 디렉터리가 이미 존재한다 → 기본은 실패, `--force`로만 재생성.

## 6. 기능 요구사항 (Functional Requirements)

- `scripts/datasets/prepare_roboflow_bristol_datasets.py`를 제공한다.
- 입력:
  - 기본 입력 데이터셋 3종(위 경로들)
  - 또는 `--sources`로 경로를 명시할 수 있다.
- 라벨 표준화:
  - 입력 클래스 폴더명이 `Type 1`, `Type-1` 등으로 섞여 있어도 `Type-1`~`Type-7`로 표준화한다.
  - `Mixed`는 라벨(1~7)에 매핑하지 않으며, 기본은 제외한다(`--include-mixed`로 포함 가능).
- 중복 처리(sha256 기반):
  - 동일 해시 이미지는 1개만 남긴다(중복 제거).
  - 동일 해시가 서로 다른 split에 등장하면 누수가 발생하므로, 다음 정책 중 하나를 지원한다.
    - `priority`(기본): `test > valid > train` 우선순위로 split을 단일화한다.
    - `fail`: split 충돌이 발견되면 실패하고 목록을 출력한다.
    - `hash`: 소스 split을 무시하고 해시 기반으로 train/valid/test를 결정한다(비율 옵션).
- 출력:
  - 기본 출력 경로: `data/processed/bristol-roboflow-merged/`
  - 폴더 구조: `<split>/<Type-N>/<image files>`
  - `metadata.csv` 생성(최소 컬럼: `relpath,label,split,sha256,source_dataset,source_relpath`)
  - 실행 메타데이터 파일 생성(예: `_PREPARE_METADATA.json`)

## 7. 비기능 요구사항 (NFR)

- 성능:
  - 출력 생성은 `copy|hardlink|symlink` 모드를 제공해 디스크 사용을 제어한다.
- 보안/프라이버시:
  - 이미지 원문을 로그에 출력하지 않는다.
  - `data/` 하위는 Git에 커밋하지 않는다.
- 재현성:
  - 동일 입력에 대해 동일 결과(파일명 규칙/해시 기반)로 생성한다.

## 8. 데이터 / 인터페이스(선택)

### 입력 데이터셋(현 상태)

- `Bristol Stool.v2i.folder` (CC BY 4.0)
  - https://universe.roboflow.com/project-ap1yb/bristol-stool-slqqx
  - 총 174장 (train 122 / valid 34 / test 18), 클래스: `Type-1`~`Type-7`
- `Bristol-Stool-Boost.v1i.folder` (CC BY 4.0)
  - https://universe.roboflow.com/yuvaraj-tsaro/bristol-stool-boost-thnj2
  - 총 247장 (train 172 / valid 50 / test 25), 클래스: `Type 1`~`Type 7` (+ `Mixed` 4장, train에만 존재)
- `Stool classification.v1i.folder` (CC BY 4.0)
  - https://universe.roboflow.com/project-ap1yb/stool-classification-ylqs6
  - 총 132장 (train 93 / valid 26 / test 13), 클래스: `Type-1`~`Type-7`(단, test에 `Type-6` 없음)

### 중복(sha256) 개요

- 위 3종 전체 합계: 553개 파일
- 유니크(sha256) 이미지: 421개
- 중복: 132개 (데이터셋 간 중복)

### 출력(정제 결과, 기본 옵션)

- 명령: `python scripts/datasets/prepare_roboflow_bristol_datasets.py`
  - 기본 split 정책: `priority`
  - 기본 `Mixed` 처리: 제외
- 출력 경로: `data/processed/bristol-roboflow-merged/`
  - 입력 파일(비-Mixed): 549개
  - 유니크 이미지(비-Mixed): 417개
  - 중복 제거: 132개
  - split 분포: train 267 / valid 96 / test 54
  - 산출물: `metadata.csv`, `_PREPARE_METADATA.json`, `_DUPLICATES.json`

## 9. 에러 처리 원칙

- 파괴적 동작(기존 출력 삭제)은 `--force` 없이는 수행하지 않는다.
- split 충돌/라벨 파싱 실패 등은 “원인 + 해결 가이드”를 출력한다.

## 10. Acceptance Criteria (AC)

- [x] 본 스펙 파일이 추가되어 있다.
- [x] `scripts/datasets/prepare_roboflow_bristol_datasets.py`가 추가되어 있다.
- [x] 스크립트 실행으로 `data/processed/bristol-roboflow-merged/`가 생성된다.
- [x] 라벨 폴더명이 `Type-1`~`Type-7`로 표준화되어 있다.
- [x] 중복 이미지가 제거되고, split 충돌 정책이 적용된다.
- [x] `metadata.csv`와 실행 메타데이터 파일이 생성된다.

## 11. Test Plan

- Integration:
  - 로컬에서 스크립트 실행 후, 출력 폴더/메타데이터 존재 확인
  - `metadata.csv`의 `sha256`가 유니크한지 확인
- Manual:
  - `data/processed/.../train|valid|test`에 동일 파일(해시)이 중복되지 않는지 확인

## 12. 롤아웃 / 마이그레이션(선택)

- 출력은 언제든 재생성 가능하므로, 필요 시 `--force`로 재빌드한다.

## 13. 오픈 이슈 / 질문

- 없음 (현재 기본값: `split_mode=priority`, `Mixed` 제외)
