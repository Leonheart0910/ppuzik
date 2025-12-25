from __future__ import annotations

import torch

from scripts.training.train_baseline_classifier import focal_loss, inverse_frequency_class_weights


def test_inverse_frequency_class_weights_values() -> None:
    # counts: [2, 1, 3] -> weights = total / (k * count) = 6 / (3*count) = 2/count
    w = inverse_frequency_class_weights([0, 0, 1, 2, 2, 2], num_classes=3)
    assert w.shape == (3,)
    assert torch.allclose(w, torch.tensor([1.0, 2.0, 2.0 / 3.0]), atol=1e-6)


def test_focal_loss_backward_smoke() -> None:
    torch.manual_seed(0)
    logits = torch.randn(5, 3, requires_grad=True)
    targets = torch.tensor([0, 1, 2, 1, 0], dtype=torch.long)
    loss = focal_loss(logits, targets, gamma=1.5, weight=None)
    assert loss.ndim == 0
    loss.backward()
    assert logits.grad is not None

