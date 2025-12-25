# DATA LICENSES (Summary)

이 저장소는 민감 이미지를 포함하지 않으며(`data/`는 gitignore), 아래는 **로컬 실험을 위해 사용한 외부 데이터셋의 라이선스 요약**입니다.
실제 사용/배포(특히 모델 가중치 배포 포함) 전에는 각 데이터셋의 원문 라이선스를 반드시 재확인하세요.

## Sources

### Roboflow (folder exports)

- `data/external/Bristol-Stool-Boost.v1i.folder/` — `License: CC BY 4.0` (`README.dataset.txt`)
- `data/external/Bristol Stool.v2i.folder/` — `License: CC BY 4.0` (`README.dataset.txt`)
- `data/external/Stool classification.v1i.folder/` — `License: CC BY 4.0` (`README.dataset.txt`)

### Kaggle

- `tomerzilbershtein/bristol-stool-categorized-photos` — `CC0: Public Domain` (Kaggle dataset page/API 기준)
- `dmoneyballer/type1..type6` — **License: Unknown** (Kaggle dataset view API에서 확인 불가)
  - 권장: 라이선스가 명확해질 때까지 **재배포/상업적 사용/모델 가중치 배포는 보류**

## Notes

- “원본 이미지 재배포 금지” 조건이 있는 데이터셋은 모델 배포에도 제약이 생길 수 있습니다(파생물/모델 배포 허용 여부 포함).
- 민감 이미지 특성상, 예시 이미지(샘플) 공개는 최소화하고 필요 시 익명화/권한/동의를 확인하세요.

