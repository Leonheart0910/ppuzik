# ADR 0001: Inference API와 MCP 래퍼 분리

- Date: 2025-12-24
- Status: Accepted

## Context

- ppuzik은 “대변 사진 → Bristol Type(1~7)” 분류 결과를 MCP tool로 제공하는 것이 목표다.
- 입력은 민감 이미지이므로, 로그/저장/관측성 정책을 중앙에서 통제할 필요가 있다.
- 학습/평가 스크립트와 운영 추론 경로를 분리해 재현성과 안전성을 확보하고 싶다.

## Decision

- 핵심 추론 로직은 `src/ppuzik/predictor.py`(라이브러리)로 구현한다.
- 운영 노출 지점은 2개로 분리한다.
  - HTTP 추론 API: `src/ppuzik/api.py` + `scripts/serve/run_inference_api.py`
  - MCP tool 서버(래퍼): `src/ppuzik/mcp_server.py` + `scripts/mcp/run_mcp_server.py`

## Consequences

- 장점:
  - 동일한 게이트/캘리브레이션/출력 스키마를 API/MCP에서 재사용 가능
  - 로그/무저장 정책을 래퍼 계층에서 일관되게 적용 가능
- 단점:
  - 배포 형태가 2개(API, MCP)로 늘어나 운영 문서가 필요

## Alternatives Considered

- MCP 서버가 직접 모델을 서빙(HTTP API 없이 단일 프로세스)
  - 단순하지만, 향후 인증/레이트리밋/서빙 확장 시 구조 변경이 커질 수 있음

## References

- `docs/specs/2025-12-24-inference-api-mcp-server.md`

