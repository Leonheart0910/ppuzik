from __future__ import annotations

import torch

from ppuzik.predictor import energy_score, ood_reasons, should_abstain_low_confidence
from ppuzik.thresholds import OODThresholds


def test_energy_score_matches_logsumexp() -> None:
    logits = torch.tensor([[0.0, 0.0], [1.0, -1.0]], dtype=torch.float32)
    expected = -torch.logsumexp(logits, dim=1)
    got = energy_score(logits)
    assert torch.allclose(got, expected)


def test_ood_reasons_msp_and_energy() -> None:
    thresholds = OODThresholds(msp_threshold=0.7, energy_threshold=-0.2)
    reasons = ood_reasons(confidence=0.5, energy=0.0, thresholds=thresholds)
    assert set(reasons) == {"msp_below_ood_threshold", "energy_above_threshold"}


def test_low_confidence_abstain() -> None:
    assert should_abstain_low_confidence(confidence=0.5, msp_threshold=0.6) is True
    assert should_abstain_low_confidence(confidence=0.5, msp_threshold=None) is False

