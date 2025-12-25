# Day 12–13 — 추론 API(FastAPI) + MCP 서버 래핑(로컬/보안)

- Date: 2025-12-24
- Owner: junseok
- Status: Implemented

## 1. 배경 / 문제

현재까지는 학습/평가/캘리브레이션 및 게이트(quality/OOD/abstain) 로직이 “스크립트/로컬 실행” 중심이다.
실제 사용(예: Codex/MCP 도구 호출)을 위해서는 **(A) 추론 서비스**와 **(B) MCP tool 서버**가 필요하다.

또한 입력은 민감 이미지이므로, 기본 동작이 **무저장**이어야 하고 로그에 이미지 원문/재식별 정보가 남지 않도록 해야 한다.

## 2. 목표 (Goals)

- FastAPI 기반의 추론 HTTP API를 제공한다.
  - 입력: `image_base64`(data URL 또는 raw base64)
  - 출력: Bristol Type(1~7) 또는 `abstain`(reason 포함) + 확률/스코어 + 품질 지표
- MCP 서버를 “도구 래퍼”로 제공한다.
  - Tool: `classify_bristol_type`
  - 로컬 실행(stdio) 기본값을 제공한다.
- 보안/프라이버시 원칙을 준수한다.
  - 요청/응답 로그에 이미지(base64/바이너리) 및 절대경로를 남기지 않는다.
  - 기본 동작은 무저장(in-memory) 추론이다.

## 3. 범위 제외 (Non-goals)

- 외부(원격) 배포/스케일링(쿠버네티스 등)
- 사용자 업로드 영구 저장/학습 재사용(옵트인 포함)
- stool vs non-stool 이진 모델 학습(후속)

## 4. 전제 / 제약 (Assumptions & Constraints)

- 모델 체크포인트는 `scripts/training/train_baseline_classifier.py` 포맷(`checkpoint_best.pt`)을 따른다.
- 캘리브레이션/abstain 임계값은 `thresholds.json`을 통해 주입한다.
- OOD 임계값은 (있으면) `ood_thresholds.json`을 통해 주입한다.
- 추론은 로컬 우선이며, 기본 실행은 단일 프로세스(또는 제한된 워커)에서 수행한다.

## 5. 사용자 시나리오

- Happy path:
  - 사용자가 정상 대변 사진(base64)을 입력 → `reason=ok` + `pred_type=1..7` 반환
  - 사용자가 흐린/어두운 사진 입력 → `reason=quality_failure` + 재촬영 안내 가능
  - 사용자가 비대변/OOD 입력 → `reason=ood` 또는 `reason=low_confidence`로 abstain
- Edge cases:
  - 잘못된 base64/포맷 → 400 에러(이미지 원문 포함 금지)
  - 인증 토큰이 설정된 상태에서 미제공/불일치 → 401

## 6. 기능 요구사항 (Functional Requirements)

### 6.1 FastAPI 추론 서비스

- Endpoint:
  - `GET /health` → `{ "status": "ok" }`
  - `POST /v1/classify` → request/response 스키마는 아래 “8. 데이터/인터페이스” 참조
- 모델/임계값 로딩:
  - 서버 시작 시 1회 로딩(요청마다 재로딩 금지)
  - 환경변수/CLI 인자 등으로 경로 지정 가능해야 함
- 인증(선택):
  - `PPUZIK_API_TOKEN`이 설정되면 `Authorization: Bearer <token>`을 요구한다.

### 6.2 MCP tool 서버(래퍼)

- Tool name: `classify_bristol_type`
- 입력: `image_base64`(필수)
- 출력: 추론 API와 동일한 구조화 결과(또는 그 subset)
- stdio 서버는 stdout에 임의 로그를 쓰지 않는다(프로토콜 보호).

## 7. 비기능 요구사항 (NFR)

- 성능:
  - 단일 이미지 추론 기준 “수 초 내” 응답(디바이스/해상도에 따라 상이)
- 보안/프라이버시:
  - 로그에 이미지 원문/EXIF/절대경로 출력 금지
  - 기본값 무저장(파일 저장/캐시 저장 금지)
- 운영/관측성(로그/메트릭/알람):
  - 최소한의 이벤트 로그만(요청 ID, 결과 reason 등) 남기되 민감정보는 배제

## 8. 데이터 / 인터페이스(선택)

- Request(JSON):
  - `image_base64: string`
- Response(JSON):
  - `pred_type: number|null` (1~7 또는 null=abstain)
  - `label: string|null` (예: `Type-3`)
  - `description_ko: string`
  - `probs: number[7]`
  - `confidence: number` (MSP)
  - `energy: number`
  - `reason: "ok"|"quality_failure"|"ood"|"low_confidence"`
  - `reason_detail: string[]`
  - `quality: { ok: boolean, reasons: string[], metrics: object }`
  - `model_version: string`
  - `preprocess_version: string`

## 9. 에러 처리 원칙

- 잘못된 입력(base64/이미지 디코딩 실패)은 400으로 응답한다.
- 인증 실패는 401으로 응답한다.
- 내부 예외는 500으로 응답하되, 민감 정보(이미지/경로)를 포함하지 않는다.

## 10. Acceptance Criteria (AC)

- [x] FastAPI 서비스가 `GET /health`, `POST /v1/classify`를 제공한다.
- [x] 요청 본문(base64)이 로그/에러 메시지로 노출되지 않는다.
- [x] `PPUZIK_API_TOKEN` 설정 시 bearer 토큰 인증이 동작한다.
- [x] MCP tool `classify_bristol_type`가 동작하며 stdout 로깅으로 프로토콜을 깨지 않는다.
- [x] pytest가 통과한다.

## 11. Test Plan

- Unit:
  - base64 더미 이미지로 decode + 응답 스키마 스모크
  - 토큰 인증 성공/실패 케이스
- Integration:
  - FastAPI TestClient로 `/v1/classify` 호출(저장 없이)
  - MCP 서버는 tool 함수 단위 호출(저장 없이)
- E2E/Manual:
  - 로컬에서 `uvicorn` 실행 후 curl로 호출
  - Codex(MCP) 설정으로 tool 호출 확인

## 12. 롤아웃 / 마이그레이션(선택)

- Day 14 리포트/문서에 실행 방법과 환경변수 예시를 포함한다.

## 13. 오픈 이슈 / 질문

- 멀티프로세스/멀티워커 구성 시 torch(mps/cuda) 안정성 검토(후속)
- OOD 임계값은 운영 환경 OOD 데이터로 재조정 필요
