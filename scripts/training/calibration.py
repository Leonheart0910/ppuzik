from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
import torch.nn.functional as F


def apply_temperature(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    t = float(temperature)
    if t <= 0:
        raise ValueError("temperature must be > 0")
    return logits / t


def negative_log_likelihood(logits: torch.Tensor, targets: torch.Tensor) -> float:
    return float(F.cross_entropy(logits, targets).detach().cpu())


def fit_temperature(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    max_iter: int = 50,
) -> float:
    if logits.ndim != 2:
        raise ValueError("logits must be 2D (N, C)")
    if targets.ndim != 1:
        raise ValueError("targets must be 1D (N,)")
    if logits.shape[0] != targets.shape[0]:
        raise ValueError("logits and targets must have same N")

    logits_cpu = logits.detach().to("cpu", dtype=torch.float32)
    targets_cpu = targets.detach().to("cpu", dtype=torch.long)

    log_t = torch.nn.Parameter(torch.zeros(1, dtype=torch.float32))

    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad(set_to_none=True)
        t = torch.exp(log_t)
        loss = F.cross_entropy(logits_cpu / t, targets_cpu)
        loss.backward()
        return loss

    optimizer.step(closure)
    t_final = float(torch.exp(log_t).detach().cpu())
    if not (t_final > 0 and torch.isfinite(torch.tensor(t_final))):
        raise RuntimeError("failed to fit a finite positive temperature")
    return t_final


@dataclass(frozen=True)
class ECEBinRow:
    bin_idx: int
    lower: float
    upper: float
    count: int
    accuracy: float
    confidence: float


def expected_calibration_error(
    probs: torch.Tensor,
    targets: torch.Tensor,
    *,
    n_bins: int = 15,
) -> tuple[float, list[ECEBinRow]]:
    if probs.ndim != 2:
        raise ValueError("probs must be 2D (N, C)")
    if targets.ndim != 1:
        raise ValueError("targets must be 1D (N,)")
    if probs.shape[0] != targets.shape[0]:
        raise ValueError("probs and targets must have same N")
    if n_bins <= 0:
        raise ValueError("n_bins must be > 0")

    probs_cpu = probs.detach().to("cpu", dtype=torch.float32)
    targets_cpu = targets.detach().to("cpu", dtype=torch.long)

    conf, preds = probs_cpu.max(dim=1)
    correct = (preds == targets_cpu).to(torch.float32)

    ece = 0.0
    rows: list[ECEBinRow] = []
    edges = torch.linspace(0.0, 1.0, n_bins + 1)
    n = float(conf.numel())

    for i in range(n_bins):
        lo = float(edges[i].item())
        hi = float(edges[i + 1].item())
        if i == n_bins - 1:
            mask = (conf >= lo) & (conf <= hi)
        else:
            mask = (conf >= lo) & (conf < hi)

        cnt = int(mask.sum().item())
        if cnt == 0:
            rows.append(ECEBinRow(i, lo, hi, 0, 0.0, 0.0))
            continue

        acc = float(correct[mask].mean().item())
        cavg = float(conf[mask].mean().item())
        ece += abs(acc - cavg) * (cnt / n)
        rows.append(ECEBinRow(i, lo, hi, cnt, acc, cavg))

    return float(ece), rows


@dataclass(frozen=True)
class CoverageRiskRow:
    tau: float
    coverage: float
    risk: float
    num_selected: int


def coverage_risk_curve(
    confidences: torch.Tensor,
    correct: torch.Tensor,
    *,
    taus: Iterable[float],
) -> list[CoverageRiskRow]:
    conf = confidences.detach().to("cpu", dtype=torch.float32).flatten()
    ok = correct.detach().to("cpu").flatten()
    if conf.shape[0] != ok.shape[0]:
        raise ValueError("confidences and correct must have same N")

    n = int(conf.numel())
    rows: list[CoverageRiskRow] = []

    for tau in taus:
        t = float(tau)
        mask = conf >= t
        sel = int(mask.sum().item())
        if sel == 0:
            rows.append(CoverageRiskRow(tau=t, coverage=0.0, risk=0.0, num_selected=0))
            continue
        cov = sel / n
        acc = float(ok[mask].to(torch.float32).mean().item())
        risk = 1.0 - acc
        rows.append(CoverageRiskRow(tau=t, coverage=float(cov), risk=float(risk), num_selected=sel))

    return rows


def select_tau_for_max_coverage(rows: list[CoverageRiskRow], *, target_risk: float) -> CoverageRiskRow | None:
    tr = float(target_risk)
    if tr < 0 or tr > 1:
        raise ValueError("target_risk must be in [0, 1]")

    eligible = [r for r in rows if r.num_selected > 0 and r.risk <= tr]
    if not eligible:
        return None
    eligible.sort(key=lambda r: (r.coverage, -r.tau))
    return eligible[-1]

