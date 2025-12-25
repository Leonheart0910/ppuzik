from __future__ import annotations

import threading
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from ppuzik.image_io import decode_image_base64
from ppuzik.predictor import Prediction, Predictor, prediction_to_dict


class ClassifyRequest(BaseModel):
    image_base64: str = Field(..., min_length=1, description="data URL 또는 raw base64")


class ClassifyResponse(BaseModel):
    pred_type: int | None
    label: str | None
    description_ko: str
    probs: list[float]
    confidence: float
    energy: float
    reason: str
    reason_detail: list[str]
    quality: dict[str, Any]
    model_version: str
    preprocess_version: str


def _require_bearer_token(*, expected_token: str | None, authorization: str | None) -> None:
    if not expected_token:
        return
    if not authorization or not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing_bearer_token")
    token = authorization.removeprefix("Bearer ").strip()
    if token != expected_token:
        raise HTTPException(status_code=401, detail="invalid_bearer_token")


def create_app(*, predictor: Predictor, api_token: str | None = None) -> FastAPI:
    app = FastAPI(title="ppuzik inference api", version="0.1.0")

    app.state.predictor = predictor
    app.state.api_token = api_token
    app.state.infer_lock = threading.Lock()

    def get_predictor() -> Predictor:
        return app.state.predictor

    def auth_dep(authorization: str | None = Header(default=None)) -> None:
        _require_bearer_token(expected_token=app.state.api_token, authorization=authorization)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/v1/classify", response_model=ClassifyResponse, dependencies=[Depends(auth_dep)])
    def classify(req: ClassifyRequest, predictor_: Predictor = Depends(get_predictor)) -> dict[str, Any]:
        try:
            img = decode_image_base64(req.image_base64)
        except Exception:  # noqa: BLE001
            raise HTTPException(status_code=400, detail="invalid_image_base64") from None

        with app.state.infer_lock:
            pred: Prediction = predictor_.predict(img)

        return prediction_to_dict(pred)

    return app

