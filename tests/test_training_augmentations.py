from __future__ import annotations

import random

import torch
from PIL import Image

from scripts.training.train_baseline_classifier import build_transforms


def test_build_transforms_presets_smoke() -> None:
    img_size = 224
    img = Image.new("RGBA", (256, 256), color=(10, 20, 30, 255))

    for preset in ["none", "light", "baseline", "strong"]:
        random.seed(0)
        torch.manual_seed(0)

        train_tf, eval_tf = build_transforms(img_size, preset)
        out_train = train_tf(img)
        out_eval = eval_tf(img)

        assert isinstance(out_train, torch.Tensor)
        assert isinstance(out_eval, torch.Tensor)
        assert out_train.shape == (3, img_size, img_size)
        assert out_eval.shape == (3, img_size, img_size)

