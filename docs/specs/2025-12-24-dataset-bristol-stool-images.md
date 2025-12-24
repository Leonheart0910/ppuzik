# Bristol Stool 이미지 데이터셋 확보 (Kaggle)

- Date: 2025-12-24
- Owner: junseok
- Status: Implemented

## 1. 배경 / 문제

`ppuzik`은 사람의 배변(대변) **이미지**를 입력으로 받아 **Bristol Stool Scale(1~7)**로 분류하는 MCP 서버를 목표로 한다.

모델 학습/평가 및 예시 입력 검증을 위해, Bristol 범주(1~7)가 라벨링된 이미지 데이터셋을 재현 가능하게 확보할 필요가 있다.

## 2. 목표 (Goals)

- Kaggle 데이터셋 `tomerzilbershtein/bristol-stool-categorized-photos`를 **재현 가능하게 다운로드**한다.
- 프로젝트 내 표준 경로(예: `data/external/...`)에 데이터가 위치하도록 한다.
- 데이터셋은 대용량/민감 데이터일 수 있으므로 **Git 추적 대상에서 제외**한다.
- 다운로드 결과(버전/경로/일시)를 최소한으로 기록해 재현성과 디버깅을 돕는다.

## 3. 범위 제외 (Non-goals)

- 데이터 정제/중복 제거/품질 검수.
- 학습 파이프라인/모델 아키텍처/성능 개선.
- 라벨 오류 수정 또는 추가 라벨링 작업.

## 4. 전제 / 제약 (Assumptions & Constraints)

- Kaggle 다운로드를 위해 아래 중 하나가 필요하다.
  - `~/.kaggle/kaggle.json` (권장), 또는
  - 환경변수 `KAGGLE_USERNAME`, `KAGGLE_KEY`
- 네트워크 접근이 가능해야 한다.
- 이미지 데이터는 민감할 수 있으므로, 기본 원칙은 **로컬에서만 사용**하며 외부 전송/공유를 금지한다.
- 디스크 용량이 충분해야 한다(정확한 용량은 다운로드 후 기록).

## 5. 사용자 시나리오

- Happy path:
  - 개발자가 `scripts/datasets/download_bristol_stool_dataset.py`를 실행한다.
  - 데이터가 `data/external/bristol-stool-categorized-photos/` 아래로 준비된다.
  - 스크립트가 데이터 경로와 간단한 요약(파일 수, 최상위 디렉터리 등)을 출력한다.
- Edge cases:
  - Kaggle 인증 정보가 없어 다운로드가 실패한다 → 해결 방법(인증 설정)을 에러 메시지로 안내한다.
  - 대상 디렉터리에 이미 데이터가 있다 → 기본은 실패, `--force`로 재다운로드 허용.
  - `kagglehub` 미설치 → 설치 안내를 제공한다.

## 6. 기능 요구사항 (Functional Requirements)

- `scripts/datasets/`에 데이터셋 다운로드 스크립트를 제공한다.
  - 기본 데이터셋: `tomerzilbershtein/bristol-stool-categorized-photos`
  - 기본 출력 경로: `data/external/bristol-stool-categorized-photos/`
  - 동작 옵션: `--force`, `--mode (copy|symlink|hardlink)`(선택)
- `data/` 디렉터리 구조 및 용도를 설명하는 문서(`data/README.md`)를 제공한다.
- 데이터 파일은 Git에 포함되지 않도록 `.gitignore` 규칙을 추가한다.
- 다운로드 후, 실제로 저장된 데이터의 경로 및 최소 메타데이터(다운로드 일시, 소스 slug)를 기록한다.

## 7. 비기능 요구사항 (NFR)

- 성능:
  - 대용량 파일 복사에 시간이 걸릴 수 있으므로, 필요 시 `symlink/hardlink` 모드를 제공한다.
- 보안/프라이버시:
  - 로그에 이미지 파일 내용을 출력하지 않는다.
  - 데이터셋을 리포지토리/원격 저장소에 커밋하지 않는다.
- 운영/관측성(로그/메트릭/알람):
  - 스크립트는 실패 원인을 구체적으로 출력한다(인증/네트워크/경로 문제 등).

## 8. 데이터 / 인터페이스(선택)

- 데이터 소스:
  - Kaggle: `tomerzilbershtein/bristol-stool-categorized-photos`
- 다운로드 버전:
  - KaggleHub 최신 다운로드 기준 `versions/1` (2025-12-24)
- 프로젝트 내 위치(제안):
  - `data/external/bristol-stool-categorized-photos/`
- 라벨/디렉터리 구조:
  - (KaggleHub 최신 버전 기준) `data/external/bristol-stool-categorized-photos/Training/`
    - `Type 1` ~ `Type 7` 디렉터리: Bristol Stool Scale 라벨(1~7)
    - `Mixed` 디렉터리: 혼합/불명확 샘플(라벨 1~7에 매핑하지 않음; 기본은 학습/평가에서 제외)
  - 파일 유형: `.jpg`, `.jpeg`, `.png`, `.webp`
  - 샘플 수(총 132개):
    - `Type 1`: 5
    - `Type 2`: 13
    - `Type 3`: 13
    - `Type 4`: 36
    - `Type 5`: 22
    - `Type 6`: 24
    - `Type 7`: 15
    - `Mixed`: 4
  - 다운로드 크기(프로젝트 경로 복사본 기준): 약 32MB

## 9. 에러 처리 원칙

- 사용자가 해결 가능한 에러는 “원인 + 해결 방법”을 함께 출력한다.
  - 예: Kaggle 인증 누락 → `~/.kaggle/kaggle.json` 설정 방법 안내
- 파괴적 동작(기존 데이터 삭제)은 `--force` 없이는 수행하지 않는다.

## 10. Acceptance Criteria (AC)

- [x] `docs/specs/2025-12-24-dataset-bristol-stool-images.md`가 존재하고, 데이터셋 소스/경로/원칙이 명시되어 있다.
- [x] `scripts/datasets/`에 데이터셋 다운로드 스크립트가 추가되어 있다.
- [x] `data/README.md`가 추가되어 있고, 데이터 저장 규칙이 문서화되어 있다.
- [x] `.gitignore`에 데이터 디렉터리(`data/`)가 커밋되지 않도록 규칙이 포함되어 있다.
- [x] 스크립트를 실행하면 데이터셋이 다운로드되고, 결과 경로가 출력된다.
- [x] 다운로드 후 실제 데이터 구조(최상위 폴더/파일 유형 등)를 스펙에 반영(업데이트)한다.

## 11. Test Plan

- Unit:
  - (선택) 스크립트의 경로 검증/옵션 파싱 로직을 단위 테스트한다.
- Integration:
  - 로컬에서 `python scripts/datasets/download_bristol_stool_dataset.py` 실행 → `data/external/...`에 파일이 생성되는지 확인.
- E2E/Manual:
  - `.git status`로 `data/`가 추적되지 않는지 확인.
  - 데이터 최상위 구조(디렉터리명/카테고리 폴더) 확인 후 본 스펙의 “라벨/디렉터리 구조”에 기록.

## 12. 롤아웃 / 마이그레이션(선택)

- 기존 데이터가 있으면 `--force`로 덮어쓴다(기본은 안전하게 실패).

## 13. 오픈 이슈 / 질문

- 데이터 저장 방식 기본값은 `copy`로 둘지, 용량 절약을 위해 `hardlink/symlink`를 기본으로 둘지?
- 학습/평가에 사용할 “정답 라벨”은 디렉터리명 기반인지, 별도 메타데이터 파일 기반인지?
