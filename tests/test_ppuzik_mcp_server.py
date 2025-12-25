from __future__ import annotations

import asyncio
import base64
import json
from io import BytesIO

from PIL import Image

from ppuzik.mcp_server import create_ppuzik_mcp
from ppuzik.predictor import Prediction


class _StubPredictor:
    def predict(self, img: Image.Image) -> Prediction:  # noqa: ARG002
        return Prediction(
            pred_type=2,
            probs=[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            confidence=1.0,
            energy=-0.5,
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


def test_mcp_tool_returns_json_string() -> None:
    mcp = create_ppuzik_mcp(predictor=_StubPredictor())  # type: ignore[arg-type]

    async def _run() -> tuple[object, object]:
        return await mcp.call_tool("classify_bristol_type", {"image_base64": _dummy_png_base64()})

    content_blocks, structured = asyncio.run(_run())
    assert isinstance(structured, dict)
    assert "result" in structured

    payload = json.loads(structured["result"])
    assert payload["pred_type"] == 2
    assert payload["label"] == "Type-2"

