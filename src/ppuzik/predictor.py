from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from ppuzik.bristol import bristol_description_ko
from ppuzik.quality import QualityResult, assess_quality
from ppuzik.thresholds import CalibrationThresholds, OODThresholds, load_calibration_thresholds, load_ood_thresholds


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class Prediction:
    pred_type: int | None
    probs: list[float]
    confidence: float
    energy: float
    reason: str
    reason_detail: list[str]
    quality: dict[str, Any]
    model_version: str
    preprocess_version: str


def _ensure_rgb(im: Any) -> Any:
    if hasattr(im, "convert"):
        return im.convert("RGB")
    return im


def build_eval_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Lambda(_ensure_rgb),
            transforms.Resize(int(round(img_size * 256 / 224))),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def _pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def energy_score(logits: torch.Tensor) -> torch.Tensor:
    # Energy-based OOD score: higher => more OOD-like (when using -logsumexp).
    return -torch.logsumexp(logits, dim=1)


def ood_reasons(*, confidence: float, energy: float, thresholds: OODThresholds) -> list[str]:
    reasons: list[str] = []
    if thresholds.msp_threshold is not None and confidence < float(thresholds.msp_threshold):
        reasons.append("msp_below_ood_threshold")
    if thresholds.energy_threshold is not None and energy > float(thresholds.energy_threshold):
        reasons.append("energy_above_threshold")
    return reasons


def should_abstain_low_confidence(*, confidence: float, msp_threshold: float | None) -> bool:
    return msp_threshold is not None and confidence < float(msp_threshold)


class Predictor:
    def __init__(
        self,
        *,
        checkpoint_path: str | Path,
        device: str = "auto",
        calibration_thresholds_path: str | Path | None = None,
        ood_thresholds_path: str | Path | None = None,
    ) -> None:
        try:
            import timm  # noqa: WPS433
        except ModuleNotFoundError as e:
            raise RuntimeError('Missing dependency: "timm". Install with: python -m pip install timm') from e

        self._timm = timm

        ckpt_path = Path(checkpoint_path)
        ckpt = torch.load(ckpt_path, map_location="cpu")
        cfg = ckpt.get("config") or {}
        backbone = cfg.get("backbone")
        img_size = cfg.get("img_size")
        classes = ckpt.get("classes")
        if not backbone or not img_size or not classes:
            raise ValueError("Checkpoint missing required fields: config.backbone, config.img_size, classes")

        self.backbone = str(backbone)
        self.img_size = int(img_size)
        self.classes: list[str] = list(classes)
        self.num_classes = len(self.classes)

        device_str = _pick_device(str(device))
        self.device_str = device_str
        self.device = torch.device(device_str)

        model = timm.create_model(self.backbone, pretrained=False, num_classes=self.num_classes)
        model.load_state_dict(ckpt["model_state_dict"])
        model.to(self.device)
        model.eval()
        self.model = model

        self.eval_tf = build_eval_transform(self.img_size)

        self.calib: CalibrationThresholds = load_calibration_thresholds(calibration_thresholds_path)
        self.ood: OODThresholds = load_ood_thresholds(ood_thresholds_path)

        # Version strings (text only; no absolute paths).
        self.model_version = ckpt_path.name
        self.preprocess_version = f"center_crop_{self.img_size}"

    @torch.no_grad()
    def predict(self, img: Image.Image) -> Prediction:
        q: QualityResult = assess_quality(img)
        if not q.ok:
            return Prediction(
                pred_type=None,
                probs=[0.0] * self.num_classes,
                confidence=0.0,
                energy=0.0,
                reason="quality_failure",
                reason_detail=q.reasons,
                quality={"ok": q.ok, "reasons": q.reasons, "metrics": asdict(q.metrics)},
                model_version=self.model_version,
                preprocess_version=self.preprocess_version,
            )

        x = self.eval_tf(img).unsqueeze(0).to(self.device)
        logits = self.model(x)
        logits_cpu = logits.detach().to("cpu")

        energy = float(energy_score(logits_cpu).item())

        # Apply temperature scaling for probabilities / MSP.
        temperature = float(self.calib.temperature) if self.calib.temperature else 1.0
        probs = torch.softmax(logits_cpu / temperature, dim=1)
        msp, pred_idx = probs.max(dim=1)
        confidence = float(msp.item())
        pred_idx_int = int(pred_idx.item())

        probs_list = [float(x) for x in probs.squeeze(0).tolist()]

        # 2nd gate: OOD thresholds (optional)
        ood_detail = ood_reasons(confidence=confidence, energy=energy, thresholds=self.ood)
        if ood_detail:
            return Prediction(
                pred_type=None,
                probs=probs_list,
                confidence=confidence,
                energy=energy,
                reason="ood",
                reason_detail=ood_detail,
                quality={"ok": q.ok, "reasons": q.reasons, "metrics": asdict(q.metrics)},
                model_version=self.model_version,
                preprocess_version=self.preprocess_version,
            )

        # Abstain: low confidence threshold (optional)
        if should_abstain_low_confidence(confidence=confidence, msp_threshold=self.calib.msp_threshold):
            return Prediction(
                pred_type=None,
                probs=probs_list,
                confidence=confidence,
                energy=energy,
                reason="low_confidence",
                reason_detail=["msp_below_threshold"],
                quality={"ok": q.ok, "reasons": q.reasons, "metrics": asdict(q.metrics)},
                model_version=self.model_version,
                preprocess_version=self.preprocess_version,
            )

        # Normal prediction
        pred_type = pred_idx_int + 1
        return Prediction(
            pred_type=pred_type,
            probs=probs_list,
            confidence=confidence,
            energy=energy,
            reason="ok",
            reason_detail=[],
            quality={"ok": q.ok, "reasons": q.reasons, "metrics": asdict(q.metrics)},
            model_version=self.model_version,
            preprocess_version=self.preprocess_version,
        )


def prediction_to_dict(pred: Prediction) -> dict[str, Any]:
    if pred.pred_type is None:
        desc = ""
        label = None
    else:
        desc = bristol_description_ko(pred.pred_type)
        label = f"Type-{pred.pred_type}"

    return {
        "pred_type": pred.pred_type,
        "label": label,
        "description_ko": desc,
        "probs": pred.probs,
        "confidence": pred.confidence,
        "energy": pred.energy,
        "reason": pred.reason,
        "reason_detail": pred.reason_detail,
        "quality": pred.quality,
        "model_version": pred.model_version,
        "preprocess_version": pred.preprocess_version,
    }


def dump_prediction_json(pred: Prediction) -> str:
    return json.dumps(prediction_to_dict(pred), ensure_ascii=False)


def _cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run a single-image prediction (debug helper).")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--thresholds", default=None)
    parser.add_argument("--ood-thresholds", default=None)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    try:
        img = Image.open(args.image)
    except Exception as e:
        img_name = Path(args.image).name
        print(f"ERROR: failed to open image ({img_name}): {type(e).__name__}", file=sys.stderr)
        return 1

    predictor = Predictor(
        checkpoint_path=args.checkpoint,
        device=args.device,
        calibration_thresholds_path=args.thresholds,
        ood_thresholds_path=args.ood_thresholds,
    )
    pred = predictor.predict(img)
    print(dump_prediction_json(pred))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
