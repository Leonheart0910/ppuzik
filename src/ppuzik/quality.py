from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class QualityMetrics:
    width: int
    height: int
    brightness: float
    saturation_low: float
    saturation_high: float
    blur_var: float


@dataclass(frozen=True)
class QualityResult:
    ok: bool
    reasons: list[str]
    metrics: QualityMetrics


def _laplacian_variance(gray01: np.ndarray) -> float:
    # gray01: (H,W) in [0,1]
    x = gray01.astype(np.float32)
    # pad edge to keep size
    p = np.pad(x, ((1, 1), (1, 1)), mode="edge")
    lap = (-4.0 * x) + p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1]
    return float(lap.var())


def assess_quality(
    img: Image.Image,
    *,
    min_side: int = 128,
    brightness_range: tuple[float, float] = (0.08, 0.92),
    saturation_limit: float = 0.75,
    blur_var_min: float = 0.0004,
) -> QualityResult:
    if img.mode != "RGB":
        img = img.convert("RGB")

    width, height = img.size
    gray = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
    brightness = float(gray.mean()) if gray.size else 0.0

    saturation_low = float((gray <= 0.02).mean()) if gray.size else 1.0
    saturation_high = float((gray >= 0.98).mean()) if gray.size else 1.0

    blur_var = _laplacian_variance(gray) if gray.size else 0.0

    reasons: list[str] = []

    if min(width, height) < int(min_side):
        reasons.append("too_small")
    lo, hi = float(brightness_range[0]), float(brightness_range[1])
    if brightness < lo:
        reasons.append("too_dark")
    if brightness > hi:
        reasons.append("too_bright")

    if saturation_low > float(saturation_limit):
        reasons.append("too_much_black")
    if saturation_high > float(saturation_limit):
        reasons.append("too_much_white")

    if blur_var < float(blur_var_min):
        reasons.append("too_blurry")

    metrics = QualityMetrics(
        width=int(width),
        height=int(height),
        brightness=brightness,
        saturation_low=saturation_low,
        saturation_high=saturation_high,
        blur_var=blur_var,
    )
    return QualityResult(ok=(len(reasons) == 0), reasons=reasons, metrics=metrics)

