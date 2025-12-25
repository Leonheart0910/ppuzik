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
from PIL import Image, ImageOps
from torchvision import datasets, transforms

# Allow running from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.training.calibration import apply_temperature  # noqa: E402


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class OODConfig:
    data_root: str
    checkpoint: str
    ood_dir: str
    id_split: str
    calibration_thresholds: str | None
    device: str
    batch_size: int
    target_id_coverage: float
    msp_q_step: float
    energy_q_step: float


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


def validate_classes(ds: datasets.ImageFolder) -> list[str]:
    expected = [f"Type-{i}" for i in range(1, 8)]
    if ds.classes != expected:
        fail(f"Unexpected classes in {ds.root}: {ds.classes} (expected: {expected})")
    return expected


def _fmt_path(path: Path) -> str:
    if path.is_relative_to(REPO_ROOT):
        return str(path.relative_to(REPO_ROOT))
    return path.name


class ImagePathDataset(torch.utils.data.Dataset[torch.Tensor]):
    def __init__(self, paths: list[Path], tf: transforms.Compose):
        self.paths = paths
        self.tf = tf

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> torch.Tensor:
        p = self.paths[idx]
        try:
            img = Image.open(p)
        except Exception as e:  # noqa: BLE001
            fail(f"Failed to open OOD image ({p.name}): {type(e).__name__}")
        img = ImageOps.exif_transpose(img)
        if img.mode != "RGB":
            img = img.convert("RGB")
        return self.tf(img)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select OOD gate thresholds (MSP + energy) using ID vs OOD images.")
    parser.add_argument("--data-root", required=True, help="Dataset root containing train/valid/test.")
    parser.add_argument("--checkpoint", required=True, help="Path to checkpoint_best.pt")
    parser.add_argument("--ood-dir", required=True, help="Directory with OOD images (flat or nested).")
    parser.add_argument("--id-split", default="valid", choices=["valid", "test"], help="ID split to use (default: valid)")
    parser.add_argument("--calibration-thresholds", default=None, help="Optional thresholds.json to read temperature.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--target-id-coverage", type=float, default=0.95, help="Minimum ID coverage constraint (default: 0.95)")
    parser.add_argument("--msp-q-step", type=float, default=0.02, help="Quantile step for MSP grid (default: 0.02)")
    parser.add_argument("--energy-q-step", type=float, default=0.01, help="Quantile step for energy grid (default: 0.01)")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Device to use (default: auto)",
    )
    parser.add_argument("--out-root", default="data/experiments/ood_gate", help='Output root (default: "data/experiments/ood_gate")')
    parser.add_argument("--run-id", default=None, help="Optional run id (default: UTC timestamp).")
    return parser.parse_args()


def load_temperature_from_thresholds(path: str | None) -> float:
    if not path:
        return 1.0
    p = Path(path)
    if not p.is_absolute():
        p = (REPO_ROOT / p).resolve()
    obj = json.loads(p.read_text(encoding="utf-8"))
    temperature = obj.get("temperature", 1.0)
    try:
        temperature = float(temperature)
    except Exception:  # noqa: BLE001
        fail("Invalid temperature in calibration thresholds.")
    if temperature <= 0:
        fail("temperature must be > 0")
    return float(temperature)


@torch.no_grad()
def collect_logits_labeled(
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


@torch.no_grad()
def collect_logits_unlabeled(
    model: torch.nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    logits_list: list[torch.Tensor] = []
    for images in loader:
        images = images.to(device)
        logits = model(images).detach().to("cpu")
        logits_list.append(logits)
    return torch.cat(logits_list, dim=0)


def energy_score(logits: torch.Tensor) -> torch.Tensor:
    return -torch.logsumexp(logits, dim=1)


def compute_msp(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    logits_t = apply_temperature(logits, temperature)
    probs = torch.softmax(logits_t, dim=1)
    conf, _ = probs.max(dim=1)
    return conf


def quantile_value(x: torch.Tensor, q: float) -> float:
    if x.numel() == 0:
        fail("Empty tensor for quantile computation.")
    q = float(q)
    q = max(0.0, min(1.0, q))
    return float(torch.quantile(x, q).item())


def write_curve_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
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
    if not (0.0 < float(args.target_id_coverage) <= 1.0):
        fail("--target-id-coverage must be in (0,1]")
    if not (0.0 < float(args.msp_q_step) <= 1.0):
        fail("--msp-q-step must be in (0,1]")
    if not (0.0 < float(args.energy_q_step) <= 1.0):
        fail("--energy-q-step must be in (0,1]")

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

    ood_dir = Path(args.ood_dir)
    if not ood_dir.is_absolute():
        ood_dir = (REPO_ROOT / ood_dir).resolve()
    if not ood_dir.exists():
        fail(f"Missing OOD directory: {ood_dir}")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    cfg_in = ckpt.get("config") or {}
    backbone = cfg_in.get("backbone")
    img_size = cfg_in.get("img_size")
    classes = ckpt.get("classes")
    if not backbone or not img_size or not classes:
        fail("Checkpoint missing required fields: config.backbone, config.img_size, classes")

    num_classes = len(classes)
    eval_tf = build_eval_transform(int(img_size))

    id_ds = load_split_dataset(data_root / str(args.id_split), eval_tf)
    validate_classes(id_ds)
    id_loader = torch.utils.data.DataLoader(
        id_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=(device_str != "cpu"),
    )

    ood_paths = sorted(
        [
            p
            for p in ood_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        ]
    )
    if not ood_paths:
        fail("No image files found in --ood-dir.")

    ood_ds = ImagePathDataset(ood_paths, eval_tf)
    ood_loader = torch.utils.data.DataLoader(
        ood_ds,
        batch_size=int(args.batch_size),
        shuffle=False,
        num_workers=0,
        pin_memory=(device_str != "cpu"),
    )

    model = timm.create_model(str(backbone), pretrained=False, num_classes=num_classes)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    id_logits, _ = collect_logits_labeled(model, id_loader, device)
    ood_logits = collect_logits_unlabeled(model, ood_loader, device)

    temperature = load_temperature_from_thresholds(args.calibration_thresholds)
    id_msp = compute_msp(id_logits, temperature)
    ood_msp = compute_msp(ood_logits, temperature)
    id_energy = energy_score(id_logits)
    ood_energy = energy_score(ood_logits)

    target = float(args.target_id_coverage)

    # Single-threshold suggestions (each alone meets target coverage on ID).
    tau_msp_suggest = quantile_value(id_msp, 1.0 - target)
    tau_energy_suggest = quantile_value(id_energy, target)

    def eval_pair(tau_msp: float, tau_energy: float) -> tuple[float, float]:
        id_pass = (id_msp >= tau_msp) & (id_energy <= tau_energy)
        id_cov = float(id_pass.float().mean().item())
        ood_rej = float(((ood_msp < tau_msp) | (ood_energy > tau_energy)).float().mean().item())
        return id_cov, ood_rej

    id_cov_suggest, ood_rej_suggest = eval_pair(tau_msp_suggest, tau_energy_suggest)

    # Joint grid search (quantile-based candidates).
    msp_q_step = float(args.msp_q_step)
    energy_q_step = float(args.energy_q_step)

    msp_qs = [round(x, 10) for x in torch.arange(0.0, 0.5000001, msp_q_step).tolist()]
    energy_qs = [round(x, 10) for x in torch.arange(target, 1.0000001, energy_q_step).tolist()]

    tau_msps = [quantile_value(id_msp, q) for q in msp_qs]
    tau_energies = [quantile_value(id_energy, q) for q in energy_qs]

    best: dict[str, float] | None = None
    top_rows: list[dict[str, object]] = []

    id_msp_ge: list[torch.Tensor] = [(id_msp >= t) for t in tau_msps]
    ood_msp_lt: list[torch.Tensor] = [(ood_msp < t) for t in tau_msps]

    for i, tau_msp in enumerate(tau_msps):
        id_msp_pass = id_msp_ge[i]
        ood_msp_rej = ood_msp_lt[i]
        for tau_energy in tau_energies:
            id_pass = id_msp_pass & (id_energy <= tau_energy)
            id_cov = float(id_pass.float().mean().item())
            if id_cov + 1e-12 < target:
                continue
            ood_rej = float((ood_msp_rej | (ood_energy > tau_energy)).float().mean().item())

            row = {"msp_threshold": tau_msp, "energy_threshold": tau_energy, "id_coverage": id_cov, "ood_reject": ood_rej}
            top_rows.append(row)

            if best is None:
                best = {"msp_threshold": tau_msp, "energy_threshold": tau_energy, "id_coverage": id_cov, "ood_reject": ood_rej}
                continue

            if ood_rej > float(best["ood_reject"]) + 1e-12:
                best = {"msp_threshold": tau_msp, "energy_threshold": tau_energy, "id_coverage": id_cov, "ood_reject": ood_rej}
                continue
            if abs(ood_rej - float(best["ood_reject"])) <= 1e-12 and id_cov > float(best["id_coverage"]) + 1e-12:
                best = {"msp_threshold": tau_msp, "energy_threshold": tau_energy, "id_coverage": id_cov, "ood_reject": ood_rej}
                continue

    # Keep top-N rows for inspection.
    top_rows_sorted = sorted(top_rows, key=lambda r: (float(r["ood_reject"]), float(r["id_coverage"])), reverse=True)[:50]

    # Curves (for visual inspection).
    msp_curve: list[dict[str, object]] = []
    for tau in sorted(set(tau_msps)):
        id_cov = float((id_msp >= tau).float().mean().item())
        ood_rej = float((ood_msp < tau).float().mean().item())
        msp_curve.append({"tau": tau, "id_coverage": id_cov, "ood_reject": ood_rej})

    energy_curve: list[dict[str, object]] = []
    for tau in sorted(set(tau_energies)):
        id_cov = float((id_energy <= tau).float().mean().item())
        ood_rej = float((ood_energy > tau).float().mean().item())
        energy_curve.append({"tau": tau, "id_coverage": id_cov, "ood_reject": ood_rej})

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path(args.out_root) / run_id
    if not out_dir.is_absolute():
        out_dir = (REPO_ROOT / out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    write_curve_csv(out_dir / "msp_curve.csv", msp_curve, fieldnames=["tau", "id_coverage", "ood_reject"])
    write_curve_csv(out_dir / "energy_curve.csv", energy_curve, fieldnames=["tau", "id_coverage", "ood_reject"])
    write_curve_csv(
        out_dir / "joint_top.csv",
        top_rows_sorted,
        fieldnames=["msp_threshold", "energy_threshold", "id_coverage", "ood_reject"],
    )

    chosen = best or {"msp_threshold": tau_msp_suggest, "energy_threshold": tau_energy_suggest, "id_coverage": id_cov_suggest, "ood_reject": ood_rej_suggest}

    report = {
        "msp_threshold": float(chosen["msp_threshold"]),
        "energy_threshold": float(chosen["energy_threshold"]),
        "config": asdict(
            OODConfig(
                data_root=str(_fmt_path(data_root)),
                checkpoint=str(_fmt_path(checkpoint_path)),
                ood_dir=str(_fmt_path(ood_dir)),
                id_split=str(args.id_split),
                calibration_thresholds=str(args.calibration_thresholds) if args.calibration_thresholds else None,
                device=device_str,
                batch_size=int(args.batch_size),
                target_id_coverage=float(args.target_id_coverage),
                msp_q_step=float(args.msp_q_step),
                energy_q_step=float(args.energy_q_step),
            )
        ),
        "created_at_utc": utc_now_iso(),
        "env": {
            "python": sys.version.split()[0],
            "torch": getattr(torch, "__version__", "unknown"),
            "platform": platform.platform(),
        },
        "checkpoint": {
            "backbone": str(backbone),
            "img_size": int(img_size),
            "num_classes": int(num_classes),
        },
        "temperature_used": float(temperature),
        "num_id": int(id_logits.shape[0]),
        "num_ood": int(ood_logits.shape[0]),
        "suggested_single": {
            "msp_threshold": float(tau_msp_suggest),
            "energy_threshold": float(tau_energy_suggest),
            "id_coverage": float(id_cov_suggest),
            "ood_reject": float(ood_rej_suggest),
        },
        "selected_joint": {
            "msp_threshold": float(chosen["msp_threshold"]),
            "energy_threshold": float(chosen["energy_threshold"]),
            "id_coverage": float(chosen["id_coverage"]),
            "ood_reject": float(chosen["ood_reject"]),
        },
    }

    (out_dir / "ood_thresholds.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Wrote: {_fmt_path(out_dir / 'ood_thresholds.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
