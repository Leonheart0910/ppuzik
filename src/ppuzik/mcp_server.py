from __future__ import annotations

import json
from typing import Any

from mcp.server.fastmcp import FastMCP
from pydantic import Field
from typing_extensions import Annotated

from ppuzik.image_io import decode_image_base64
from ppuzik.predictor import Predictor, prediction_to_dict


def create_ppuzik_mcp(*, predictor: Predictor) -> FastMCP:
    mcp = FastMCP("ppuzik_mcp")

    @mcp.tool(
        name="classify_bristol_type",
        annotations={
            "title": "Classify Bristol Stool Scale type (1-7)",
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        },
    )
    def classify_bristol_type(
        image_base64: Annotated[str, Field(min_length=1, description="data URL 또는 raw base64")],
    ) -> str:
        """Classify a stool image into Bristol Stool Scale type (1~7) or abstain.

        Returns JSON text (no image content) including:
        - pred_type (1..7 or null=abstain)
        - probs, confidence (MSP), energy
        - reason / reason_detail (quality_failure, ood, low_confidence, ok)
        """
        img = decode_image_base64(image_base64)
        pred = predictor.predict(img)
        obj: dict[str, Any] = prediction_to_dict(pred)
        return json.dumps(obj, ensure_ascii=False)

    return mcp
