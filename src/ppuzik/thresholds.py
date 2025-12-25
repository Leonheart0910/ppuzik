from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class CalibrationThresholds:
    temperature: float = 1.0
    msp_threshold: float | None = None


@dataclass(frozen=True)
class OODThresholds:
    msp_threshold: float | None = None
    energy_threshold: float | None = None


def load_calibration_thresholds(path: str | Path | None) -> CalibrationThresholds:
    if not path:
        return CalibrationThresholds()

    p = Path(path)
    obj = json.loads(p.read_text(encoding="utf-8"))
    temperature = float(obj.get("temperature", 1.0))
    msp_threshold = obj.get("msp_threshold", None)
    if msp_threshold is not None:
        msp_threshold = float(msp_threshold)
    return CalibrationThresholds(temperature=temperature, msp_threshold=msp_threshold)


def load_ood_thresholds(path: str | Path | None) -> OODThresholds:
    if not path:
        return OODThresholds()

    p = Path(path)
    obj = json.loads(p.read_text(encoding="utf-8"))
    msp_threshold = obj.get("msp_threshold", None)
    energy_threshold = obj.get("energy_threshold", None)
    if msp_threshold is not None:
        msp_threshold = float(msp_threshold)
    if energy_threshold is not None:
        energy_threshold = float(energy_threshold)
    return OODThresholds(msp_threshold=msp_threshold, energy_threshold=energy_threshold)

