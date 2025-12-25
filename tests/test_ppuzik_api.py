from __future__ import annotations

import base64
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from ppuzik.api import create_app
from ppuzik.predictor import Prediction


class _StubPredictor:
    def predict(self, img: Image.Image) -> Prediction:  # noqa: ARG002
        return Prediction(
            pred_type=3,
            probs=[0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            confidence=1.0,
            energy=-1.234,
            reason="ok",
            reason_detail=[],
            quality={"ok": True, "reasons": [], "metrics": {}},
            model_version="checkpoint_best.pt",
            preprocess_version="center_crop_224",
        )


def _dummy_png_base64() -> str:
    img = Image.new("RGB", (16, 16), color=(128, 128, 128))
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_api_classify_ok() -> None:
    app = create_app(predictor=_StubPredictor(), api_token=None)  # type: ignore[arg-type]
    client = TestClient(app)
    resp = client.post("/v1/classify", json={"image_base64": _dummy_png_base64()})
    assert resp.status_code == 200
    body = resp.json()
    assert body["pred_type"] == 3
    assert body["label"] == "Type-3"
    assert isinstance(body["probs"], list) and len(body["probs"]) == 7
    assert body["reason"] == "ok"


def test_api_classify_invalid_base64_returns_400() -> None:
    app = create_app(predictor=_StubPredictor(), api_token=None)  # type: ignore[arg-type]
    client = TestClient(app)
    resp = client.post("/v1/classify", json={"image_base64": "not_an_image"})
    assert resp.status_code == 400
    assert resp.json()["detail"] == "invalid_image_base64"


def test_api_bearer_token_auth() -> None:
    app = create_app(predictor=_StubPredictor(), api_token="secret")  # type: ignore[arg-type]
    client = TestClient(app)

    resp = client.post("/v1/classify", json={"image_base64": _dummy_png_base64()})
    assert resp.status_code == 401

    resp = client.post(
        "/v1/classify",
        json={"image_base64": _dummy_png_base64()},
        headers={"Authorization": "Bearer wrong"},
    )
    assert resp.status_code == 401

    resp = client.post(
        "/v1/classify",
        json={"image_base64": _dummy_png_base64()},
        headers={"Authorization": "Bearer secret"},
    )
    assert resp.status_code == 200

