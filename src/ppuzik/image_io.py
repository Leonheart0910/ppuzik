from __future__ import annotations

import base64
from io import BytesIO

from PIL import Image, ImageOps


def decode_image_base64(image_base64: str) -> Image.Image:
    """Decode a base64-encoded image into a PIL Image.

    - Accepts data URLs (e.g., "data:image/jpeg;base64,...") and raw base64.
    - Applies EXIF transpose and converts to RGB.
    """
    if not image_base64 or not image_base64.strip():
        raise ValueError("image_base64 is empty")

    s = image_base64.strip()
    if s.startswith("data:"):
        comma = s.find(",")
        if comma == -1:
            raise ValueError("invalid data URL for image_base64")
        s = s[comma + 1 :]

    raw = base64.b64decode(s, validate=False)
    buf = BytesIO(raw)
    img = Image.open(buf)
    img = ImageOps.exif_transpose(img)
    if img.mode != "RGB":
        img = img.convert("RGB")
    return img

