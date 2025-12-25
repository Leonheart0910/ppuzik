from __future__ import annotations

import numpy as np
from PIL import Image

from ppuzik.quality import assess_quality


def test_assess_quality_too_small() -> None:
    rng = np.random.default_rng(0)
    arr = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    res = assess_quality(img, min_side=128)
    assert res.ok is False
    assert "too_small" in res.reasons


def test_assess_quality_too_dark() -> None:
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    res = assess_quality(img, min_side=128)
    assert res.ok is False
    assert "too_dark" in res.reasons


def test_assess_quality_too_blurry_only() -> None:
    arr = np.full((256, 256, 3), 128, dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    res = assess_quality(img, min_side=128)
    assert res.ok is False
    assert "too_blurry" in res.reasons
    assert "too_dark" not in res.reasons
    assert "too_bright" not in res.reasons


def test_assess_quality_ok_for_mid_noise() -> None:
    rng = np.random.default_rng(123)
    arr = rng.integers(0, 256, size=(256, 256, 3), dtype=np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    res = assess_quality(img, min_side=128)
    assert res.ok is True
    assert res.metrics.width == 256
    assert res.metrics.height == 256

