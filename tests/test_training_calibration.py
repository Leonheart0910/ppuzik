from __future__ import annotations

import torch

from scripts.training.calibration import (
    apply_temperature,
    coverage_risk_curve,
    expected_calibration_error,
    fit_temperature,
    negative_log_likelihood,
    select_tau_for_max_coverage,
)


def test_temperature_scaling_reduces_nll_on_overconfident_logits() -> None:
    # Overconfident logits: scaling down should improve NLL.
    logits = torch.tensor(
        [
            [6.0, 0.0, 0.0],
            [0.0, 6.0, 0.0],
            [0.0, 0.0, 6.0],
            [6.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor([0, 1, 2, 0], dtype=torch.long)

    nll_before = negative_log_likelihood(logits, targets)
    t = fit_temperature(logits, targets, max_iter=50)
    scaled = apply_temperature(logits, t)
    nll_after = negative_log_likelihood(scaled, targets)
    assert t > 0
    assert nll_after <= nll_before + 1e-6


def test_expected_calibration_error_basic() -> None:
    probs = torch.tensor(
        [
            [0.9, 0.1],
            [0.6, 0.4],
            [0.2, 0.8],
            [0.51, 0.49],
        ],
        dtype=torch.float32,
    )
    targets = torch.tensor([0, 1, 1, 0], dtype=torch.long)
    ece, bins = expected_calibration_error(probs, targets, n_bins=2)
    assert 0.0 <= ece <= 1.0
    assert len(bins) == 2


def test_select_tau_for_max_coverage() -> None:
    conf = torch.tensor([0.9, 0.8, 0.7, 0.6], dtype=torch.float32)
    correct = torch.tensor([1, 0, 1, 0], dtype=torch.bool)
    rows = coverage_risk_curve(conf, correct, taus=[0.0, 0.7, 0.8, 0.9])

    sel = select_tau_for_max_coverage(rows, target_risk=0.4)
    assert sel is not None
    assert sel.risk <= 0.4

