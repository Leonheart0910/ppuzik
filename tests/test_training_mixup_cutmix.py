from __future__ import annotations

import torch

from scripts.training.augmentations import cutmix_batch, mixup_batch


def test_mixup_batch_shapes_and_lambda_range() -> None:
    torch.manual_seed(0)
    images = torch.rand(4, 3, 8, 8)
    targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    mixed, y_a, y_b, lam = mixup_batch(images, targets, alpha=0.2)
    assert mixed.shape == images.shape
    assert y_a.shape == targets.shape
    assert y_b.shape == targets.shape
    assert 0.0 <= lam <= 1.0
    assert sorted(y_b.tolist()) == sorted(targets.tolist())


def test_cutmix_batch_shapes_and_lambda_range() -> None:
    torch.manual_seed(0)
    images = torch.rand(4, 3, 8, 8)
    targets = torch.tensor([0, 1, 2, 3], dtype=torch.long)

    mixed, y_a, y_b, lam = cutmix_batch(images, targets, alpha=1.0)
    assert mixed.shape == images.shape
    assert y_a.shape == targets.shape
    assert y_b.shape == targets.shape
    assert 0.0 <= lam <= 1.0
    assert sorted(y_b.tolist()) == sorted(targets.tolist())


def test_mixing_disabled_returns_identity() -> None:
    images = torch.rand(1, 3, 8, 8)
    targets = torch.tensor([2], dtype=torch.long)

    mixed, y_a, y_b, lam = mixup_batch(images, targets, alpha=0.0)
    assert torch.allclose(mixed, images)
    assert torch.equal(y_a, targets)
    assert torch.equal(y_b, targets)
    assert lam == 1.0

