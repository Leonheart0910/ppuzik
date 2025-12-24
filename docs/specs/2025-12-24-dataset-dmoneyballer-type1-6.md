# Bristol Type별 이미지 데이터셋 확보 (Kaggle: dmoneyballer/type1~6)

- Date: 2025-12-24
- Owner: junseok
- Status: Implemented

## 1. 배경 / 문제

`ppuzik`은 배변(대변) 이미지를 기반으로 Bristol Stool Scale(1~7)을 분류하는 것을 목표로 한다.

기존 데이터셋 외에, Bristol **Type별로 분리된 Kaggle 데이터셋**(각각 `type1`…`type6`)을 추가로 확보해
데이터 다양성/학습·평가 실험에 활용할 수 있도록 한다.

## 2. 목표 (Goals)

- Kaggle 데이터셋 6종을 재현 가능하게 다운로드한다.
  - `dmoneyballer/type1`
  - `dmoneyballer/type2`
  - `dmoneyballer/type3`
  - `dmoneyballer/type4`
  - `dmoneyballer/type5`
  - `dmoneyballer/type6`
- 프로젝트 표준 경로(`data/external/...`) 아래에 타입별로 정리한다.
- 데이터는 민감/대용량일 수 있으므로 Git 추적 대상에서 제외한다.
- 다운로드 결과(버전/경로/일시/파일 수)를 최소한으로 기록한다.

## 3. 범위 제외 (Non-goals)

- 데이터셋 병합, 정제, 중복 제거, 라벨 검수.
- 모델 학습 파이프라인/성능 개선.

## 4. 전제 / 제약 (Assumptions & Constraints)

- Kaggle 인증이 필요하다. (`~/.kaggle/kaggle.json` 또는 `KAGGLE_USERNAME/KAGGLE_KEY`)
- 네트워크 접근 및 디스크 용량이 필요하다.
- 다운로드된 이미지는 민감 데이터일 수 있으므로, 기본 원칙은 로컬에서만 사용한다.

## 5. 사용자 시나리오

- Happy path:
  - 개발자가 다운로드 스크립트를 실행한다.
  - `data/external/dmoneyballer/type{N}/` 하위로 데이터가 준비된다.
- Edge cases:
  - Kaggle 인증 누락으로 실패 → 해결 방법을 출력한다.
  - 이미 데이터가 존재 → 기본은 실패, `--force`로만 덮어쓴다.
  - `kagglehub` 미설치 → 설치 방법을 안내한다.

## 6. 기능 요구사항 (Functional Requirements)

- `scripts/datasets/`에 type1~6 다운로드 스크립트를 제공한다.
  - 기본 출력 루트: `data/external/dmoneyballer/`
  - 타입별 출력: `data/external/dmoneyballer/type1` … `type6`
  - 옵션: `--types`, `--force`, `--mode (copy|symlink|hardlink)`
- 각 타입 디렉터리에 다운로드 메타데이터 파일을 남긴다.

## 7. 비기능 요구사항 (NFR)

- 성능: 대용량일 경우를 대비해 `symlink/hardlink` 모드를 지원한다.
- 보안/프라이버시: 로그에 이미지 내용을 출력하지 않고, 리포지토리에 커밋하지 않는다.

## 8. 데이터 / 인터페이스(선택)

- 소스:
  - Kaggle: `dmoneyballer/type1` … `dmoneyballer/type6`
- 다운로드 버전(2025-12-24 기준):
  - `type1`: `versions/5`
  - `type2`: `versions/5`
  - `type3`: `versions/4`
  - `type4`: `versions/4`
  - `type5`: `versions/6`
  - `type6`: `versions/4`
- 저장 경로:
  - `data/external/dmoneyballer/type{N}/`
- 디렉터리 구조:
  - 각 타입 디렉터리 루트에 이미지 파일이 위치한다(하위 폴더 없음).
  - 각 타입 디렉터리에 `_DOWNLOAD_METADATA.json`(다운로드 메타데이터)을 생성한다.
- 파일 유형:
  - `.jpg`, `.png`
  - (예외) 확장자가 없지만 실제 JPEG인 파일이 일부 존재한다.
    - `type6/type611`, `type6/type612`, `type4/type421jpg`
- 샘플 수(이미지 파일 기준, 총 125개):
  - `type1`: 11
  - `type2`: 14
  - `type3`: 15
  - `type4`: 30
  - `type5`: 28
  - `type6`: 27
- 전체 크기(프로젝트 경로 복사본 기준): 약 32MB

## 9. 에러 처리 원칙

- 사용자가 해결 가능한 문제는 “원인 + 해결 방법”을 함께 출력한다.
- 파괴적 동작(기존 데이터 삭제)은 `--force` 없이 수행하지 않는다.

## 10. Acceptance Criteria (AC)

- [x] `docs/specs/2025-12-24-dataset-dmoneyballer-type1-6.md`가 추가되어 있다.
- [x] `scripts/datasets/`에 type1~6 다운로드 스크립트가 추가되어 있다.
- [x] 스크립트 실행으로 `data/external/dmoneyballer/type1`…`type6`가 생성된다.
- [x] 다운로드 후 실제 데이터 구조/샘플 수를 스펙에 반영한다.

## 11. Test Plan

- Integration:
  - `python scripts/datasets/download_dmoneyballer_types.py` 실행
  - 각 타입 디렉터리 생성 및 파일 존재 확인
- Manual:
  - `.git status`로 `data/`가 Git에 포함되지 않는지 확인

## 12. 롤아웃 / 마이그레이션(선택)

- 기존 데이터가 있으면 `--force`로 덮어쓴다(기본은 안전하게 실패).

## 13. 오픈 이슈 / 질문

- Kaggle에 `dmoneyballer/type7`가 존재하는가? (존재하면 별도 스펙/작업으로 추가)
- 각 데이터셋의 라벨 신뢰도/출처를 어떻게 취급할 것인가?
