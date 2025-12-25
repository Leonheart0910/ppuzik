from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torchvision import datasets, transforms

# Allow running from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.training.calibration import (  # noqa: E402
    apply_temperature,
    coverage_risk_curve,
    expected_calibration_error,
    fit_temperature,
    negative_log_likelihood,
    select_tau_for_max_coverage,
)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class CalibConfig:
    data_root: str
    checkpoint: str
    device: str
    batch_size: int
    n_bins: int
    target_risk: float
    tau_step: float


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def fail(message: str, exit_code: int = 1) -> "None":
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(exit_code)


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def ensure_rgb(im: Any) -> Any:
    if hasattr(im, "convert"):
        return im.convert("RGB")
    return im


def build_eval_transform(img_size: int) -> transforms.Compose:
    return transforms.Compose(
        [
            transforms.Lambda(ensure_rgb),
            transforms.Resize(int(round(img_size * 256 / 224))),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


def load_split_dataset(split_dir: Path, tf: transforms.Compose) -> datasets.ImageFolder:
    if not split_dir.exists():
        fail(f"Missing split directory: {split_dir}")
    return datasets.ImageFolder(str(split_dir), transform=tf)


def validate_classes(*datasets_: datasets.ImageFolder) -> list[str]:
    expected = [f"Type-{i}" for i in range(1, 8)]
    for ds in datasets_:
        if ds.classes != expected:
            fail(f"Unexpected classes in {ds.root}: {ds.classes} (expected: {expected})")
    return expected


def _fmt_path(path: Path) -> str:
    if path.is_relative_to(REPO_ROOT):
        return str(path.relative_to(REPO_ROOT))
    return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fit temperature scaling on valid set and select abstain threshold.")
    parser.add_argument("--data-root", required=True, help="Dataset root containing train/valid/test.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint_best.pt")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--n-bins", type=int, default=15, help="ECE bins (default: 15)")
    parser.add_argument("--target-risk", type=float, default=0.2, help="Target risk/error for abstain threshold (default: 0.2)")
    parser.add_argument("--tau-step", type=float, default=0.01, help="Tau grid step in [0,1] (default: 0.01)")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Device to use (default: auto)",
    )
    parser.add_argument("--out-root", default="data/experiments/calibration", help='Output root (default: "data/experiments/calibration")')
    parser.add_argument("--run-id", default=None, help="Optional run id (default: UTC timestamp).")
    return parser.parse_args()


@torch.no_grad()
def collect_logits(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    model.eval()
    logits_list: list[torch.Tensor] = []
    targets_list: list[torch.Tensor] = []
    for images, targets in loader:
        images = images.to(device)
        logits = model(images).detach().to("cpu")
        logits_list.append(logits)
        targets_list.append(targets.detach().to("cpu"))
    return torch.cat(logits_list, dim=0), torch.cat(targets_list, dim=0)


def write_bins_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=["bin_idx", "lower", "upper", "count", "accuracy", "confidence"],
        )
        w.writeheader()
        w.writerows(rows)


def write_curve_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tau", "coverage", "risk", "num_selected"])
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    try:
        import timm  # noqa: WPS433
    except ModuleNotFoundError:
        fail('Missing dependency: "timm". Install with: python -m pip install timm')

    args = parse_args()
    if args.batch_size <= 0:
        fail("--batch-size must be > 0")
    if args.n_bins <= 0:
        fail("--n-bins must be > 0")
    if not (0.0 <= float(args.target_risk) <= 1.0):
        fail("--target-risk must be in [0,1]")
    if not (0.0 < float(args.tau_step) <= 1.0):
        fail("--tau-step must be in (0,1]")

    device_str = pick_device(args.device)
    device = torch.device(device_str)

    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = (REPO_ROOT / data_root).resolve()

    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_absolute():
        checkpoint_path = (REPO_ROOT / checkpoint_path).resolve()
    if not checkpoint_path.exists():
        fail(f"Missing checkpoint: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg_in = ckpt.get("config") or {}
    backbone = cfg_in.get("backbone")
    img_size = cfg_in.get("img_size")
    classes = ckpt.get("classes")
    if not backbone or not img_size or not classes:
        fail("Checkpoint missing required fields: config.backbone, config.img_size, classes")

    num_classes = len(classes)

    eval_tf = build_eval_transform(int(img_size))
    valid_ds = load_split_dataset(data_root / "valid", eval_tf)
    test_ds = load_split_dataset(data_root / "test", eval_tf)
    validate_classes(valid_ds, test_ds)

    valid_loader = torch.utils.data.DataLoader(
        valid_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=(device_str != "cpu"),
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=(device_str != "cpu"),
    )

    model = timm.create_model(str(backbone), pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    valid_logits, valid_targets = collect_logits(model, valid_loader, device)
    test_logits, test_targets = collect_logits(model, test_loader, device)

    # Pre-calibration
    valid_nll_before = negative_log_likelihood(valid_logits, valid_targets)
    test_nll_before = negative_log_likelihood(test_logits, test_targets)
    valid_probs_before = torch.softmax(valid_logits, dim=1)
    test_probs_before = torch.softmax(test_logits, dim=1)
    valid_ece_before, valid_bins_before = expected_calibration_error(valid_probs_before, valid_targets, n_bins=int(args.n_bins))
    test_ece_before, test_bins_before = expected_calibration_error(test_probs_before, test_targets, n_bins=int(args.n_bins))

    # Fit temperature on VALID only.
    temperature = fit_temperature(valid_logits, valid_targets)

    valid_logits_t = apply_temperature(valid_logits, temperature)
    test_logits_t = apply_temperature(test_logits, temperature)

    valid_nll_after = negative_log_likelihood(valid_logits_t, valid_targets)
    test_nll_after = negative_log_likelihood(test_logits_t, test_targets)

    valid_probs_after = torch.softmax(valid_logits_t, dim=1)
    test_probs_after = torch.softmax(test_logits_t, dim=1)
    valid_ece_after, valid_bins_after = expected_calibration_error(valid_probs_after, valid_targets, n_bins=int(args.n_bins))
    test_ece_after, test_bins_after = expected_calibration_error(test_probs_after, test_targets, n_bins=int(args.n_bins))

    # MSP threshold selection on VALID only (after calibration).
    valid_conf, valid_pred = valid_probs_after.max(dim=1)
    valid_correct = (valid_pred == valid_targets)

    step = float(args.tau_step)
    taus = [round(i * step, 10) for i in range(int(1.0 / step) + 1)]
    curve = coverage_risk_curve(valid_conf, valid_correct, taus=taus)
    selected = select_tau_for_max_coverage(curve, target_risk=float(args.target_risk))

    test_conf, test_pred = test_probs_after.max(dim=1)
    test_correct = (test_pred == test_targets)
    if selected is not None:
        tau = selected.tau
        mask = test_conf >= tau
        num_sel = int(mask.sum().item())
        cov_test = float(num_sel / int(test_conf.numel())) if test_conf.numel() else 0.0
        risk_test = float(1.0 - test_correct[mask].to(torch.float32).mean().item()) if num_sel else 0.0
    else:
        tau = None
        cov_test = 0.0
        risk_test = 0.0

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = (REPO_ROOT / out_root).resolve()
    out_dir = (out_root / run_id).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = CalibConfig(
        data_root=_fmt_path(data_root),
        checkpoint=_fmt_path(checkpoint_path),
        device=device_str,
        batch_size=int(args.batch_size),
        n_bins=int(args.n_bins),
        target_risk=float(args.target_risk),
        tau_step=float(args.tau_step),
    )

    thresholds = {
        "created_at": utc_now_iso(),
        "config": asdict(cfg),
        "model": {"backbone": str(backbone), "img_size": int(img_size), "num_classes": num_classes},
        "temperature": float(temperature),
        "msp_threshold": (float(tau) if tau is not None else None),
        "valid": {
            "nll_before": valid_nll_before,
            "nll_after": valid_nll_after,
            "ece_before": valid_ece_before,
            "ece_after": valid_ece_after,
            "selected": (asdict(selected) if selected is not None else None),
        },
        "test": {
            "nll_before": test_nll_before,
            "nll_after": test_nll_after,
            "ece_before": test_ece_before,
            "ece_after": test_ece_after,
            "coverage_at_tau": cov_test,
            "risk_at_tau": risk_test,
        },
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "timm": timm.__version__,
    }
    (out_dir / "thresholds.json").write_text(json.dumps(thresholds, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # CSVs
    write_bins_csv(out_dir / "reliability_valid_before.csv", [asdict(r) for r in valid_bins_before])
    write_bins_csv(out_dir / "reliability_valid_after.csv", [asdict(r) for r in valid_bins_after])
    write_bins_csv(out_dir / "reliability_test_before.csv", [asdict(r) for r in test_bins_before])
    write_bins_csv(out_dir / "reliability_test_after.csv", [asdict(r) for r in test_bins_after])

    write_curve_csv(out_dir / "coverage_risk_valid.csv", [asdict(r) for r in curve])

    # Report
    report_lines = [
        "# Calibration report (Temperature scaling + Abstain)",
        "",
        f"- created_at: {thresholds['created_at']}",
        f"- dataset: {cfg.data_root}",
        f"- checkpoint: {cfg.checkpoint}",
        f"- backbone: {backbone}",
        f"- img_size: {img_size}",
        f"- temperature: {temperature:.6f}",
        f"- target_risk(valid): {cfg.target_risk}",
        f"- selected_tau_msp(valid): {('none' if selected is None else selected.tau)}",
        "",
        "## NLL / ECE",
        "",
        f"- valid nll: {valid_nll_before:.6f} -> {valid_nll_after:.6f}",
        f"- valid ece: {valid_ece_before:.6f} -> {valid_ece_after:.6f}",
        f"- test  nll: {test_nll_before:.6f} -> {test_nll_after:.6f}",
        f"- test  ece: {test_ece_before:.6f} -> {test_ece_after:.6f}",
        "",
        "## Abstain (MSP threshold)",
        "",
    ]
    if selected is None:
        report_lines.append("- selection: no tau satisfies target_risk with non-zero coverage")
    else:
        report_lines.extend(
            [
                f"- valid coverage: {selected.coverage:.6f} (n={selected.num_selected})",
                f"- valid risk: {selected.risk:.6f}",
                f"- test coverage: {cov_test:.6f}",
                f"- test risk: {risk_test:.6f}",
            ]
        )

    (out_dir / "calibration_report.md").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    print("Done.")
    print(f"- out: {out_dir.relative_to(REPO_ROOT) if out_dir.is_relative_to(REPO_ROOT) else out_dir}")
    print(f"- temperature: {temperature:.6f}")
    print(f"- tau_msp: {('none' if selected is None else selected.tau)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

