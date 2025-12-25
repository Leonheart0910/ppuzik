from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm
from torchvision import datasets, transforms

# Allow running from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.training.augmentations import (  # noqa: E402
    RandomGaussianNoise,
    RandomJPEGCompression,
    cutmix_batch,
    mixup_batch,
)
from scripts.training.metrics import (  # noqa: E402
    accuracy_from_confusion,
    balanced_accuracy_from_confusion,
    confusion_matrix,
    confusion_to_csv_rows,
    macro_f1_from_confusion,
    mean_absolute_error,
    per_class_recall_from_confusion,
    quadratic_weighted_kappa_from_confusion,
    within_one_accuracy,
)


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


DEFAULT_DATA_ROOT = Path("data/processed/bristol-global-resplit-v2")


@dataclass(frozen=True)
class RunConfig:
    data_root: str
    backbone: str
    img_size: int
    aug_preset: str
    mixup_alpha: float
    cutmix_alpha: float
    mixing_prob: float
    vertical_flip_p: float
    perspective_p: float
    elastic_p: float
    freeze_backbone_epochs: int
    freeze_bn_running_stats: bool
    loss: str
    class_weighting: str
    focal_gamma: float
    batch_size: int
    epochs: int
    lr_head: float
    lr_backbone: float
    weight_decay: float
    label_smoothing: float
    seed: int
    num_workers: int
    device: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def fail(message: str, exit_code: int = 1) -> "None":
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(exit_code)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a 7-class Bristol baseline classifier (224) with timm.")
    parser.add_argument(
        "--data-root",
        default=str(DEFAULT_DATA_ROOT),
        help=f'Dataset root containing train/valid/test (default: "{DEFAULT_DATA_ROOT}")',
    )
    parser.add_argument(
        "--backbone",
        default="convnext_tiny",
        help='timm model name (default: "convnext_tiny")',
    )
    parser.add_argument("--img-size", type=int, default=224, help="Input image size (default: 224)")
    parser.add_argument(
        "--aug-preset",
        choices=["none", "light", "baseline", "strong"],
        default="baseline",
        help='Train-time augmentation preset (default: "baseline")',
    )
    parser.add_argument("--mixup-alpha", type=float, default=0.0, help="MixUp alpha (default: 0.0 = disabled)")
    parser.add_argument("--cutmix-alpha", type=float, default=0.0, help="CutMix alpha (default: 0.0 = disabled)")
    parser.add_argument(
        "--mixing-prob",
        type=float,
        default=1.0,
        help="Probability to apply MixUp/CutMix per batch when enabled (default: 1.0)",
    )
    parser.add_argument("--vertical-flip-p", type=float, default=0.0, help="RandomVerticalFlip p (default: 0.0 = disabled)")
    parser.add_argument("--perspective-p", type=float, default=0.0, help="RandomPerspective p (default: 0.0 = disabled)")
    parser.add_argument("--elastic-p", type=float, default=0.0, help="ElasticTransform p (default: 0.0 = disabled)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--epochs", type=int, default=15, help="Epochs (default: 15)")
    parser.add_argument("--lr", type=float, default=3e-4, help="Head learning rate (default: 3e-4)")
    parser.add_argument("--lr-head", type=float, default=None, help="Override head learning rate (default: --lr)")
    parser.add_argument("--lr-backbone", type=float, default=None, help="Backbone learning rate (default: lr_head * 0.1)")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay (default: 1e-4)")
    parser.add_argument("--label-smoothing", type=float, default=0.1, help="Label smoothing (default: 0.1)")
    parser.add_argument(
        "--loss",
        choices=["ce", "focal"],
        default="ce",
        help='Loss function (default: "ce")',
    )
    parser.add_argument(
        "--class-weighting",
        choices=["none", "inverse"],
        default="none",
        help='Class weighting strategy (default: "none")',
    )
    parser.add_argument(
        "--focal-gamma",
        type=float,
        default=1.5,
        help="Focal loss gamma (default: 1.5)",
    )
    parser.add_argument(
        "--freeze-backbone-epochs",
        type=int,
        default=0,
        help="Freeze backbone for the first N epochs (train head only). (default: 0)",
    )
    parser.add_argument(
        "--freeze-bn-running-stats",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Keep BatchNorm running stats frozen during training. (default: false)",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--num-workers", type=int, default=0, help="DataLoader workers (default: 0)")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "mps", "cuda"],
        help="Device to use (default: auto)",
    )
    parser.add_argument(
        "--out-root",
        default="data/experiments/baseline",
        help='Output root (default: "data/experiments/baseline")',
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional run id (default: UTC timestamp).",
    )
    return parser.parse_args()


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_rgb(im: Any) -> Any:
    if hasattr(im, "convert"):
        return im.convert("RGB")
    return im


def _split_head_backbone_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    if not hasattr(model, "get_classifier"):
        return [], list(model.parameters())

    head = model.get_classifier()
    if isinstance(head, str):
        head = getattr(model, head, None)
    if head is None or not isinstance(head, nn.Module):
        return [], list(model.parameters())

    head_param_ids = {id(p) for p in head.parameters()}
    head_params: list[nn.Parameter] = []
    backbone_params: list[nn.Parameter] = []
    for p in model.parameters():
        (head_params if id(p) in head_param_ids else backbone_params).append(p)
    return head_params, backbone_params


def _set_requires_grad(params: list[nn.Parameter], flag: bool) -> None:
    for p in params:
        p.requires_grad = flag


def _freeze_bn_running_stats(model: nn.Module) -> None:
    for m in model.modules():
        if isinstance(m, _BatchNorm):
            m.eval()


def inverse_frequency_class_weights(targets: list[int], num_classes: int) -> torch.Tensor:
    t = torch.tensor(targets, dtype=torch.long)
    counts = torch.bincount(t, minlength=num_classes).to(torch.float32)
    if int(counts.sum().item()) == 0:
        fail("Cannot compute class weights: empty targets")
    if torch.any(counts == 0):
        missing = [int(i) for i, c in enumerate(counts.tolist()) if c == 0]
        fail(f"Cannot compute inverse class weights: missing classes in train split: {missing}")
    total = counts.sum()
    weights = total / (counts * float(num_classes))
    return weights


def focal_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    gamma: float,
    weight: torch.Tensor | None,
) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets, reduction="none", weight=weight)
    pt = torch.softmax(logits, dim=1).gather(1, targets.unsqueeze(1)).squeeze(1)
    loss = ((1.0 - pt) ** gamma) * ce
    return loss.mean()


def build_transforms(
    img_size: int,
    aug_preset: str,
    *,
    vertical_flip_p: float = 0.0,
    perspective_p: float = 0.0,
    elastic_p: float = 0.0,
) -> tuple[transforms.Compose, transforms.Compose]:
    to_rgb = transforms.Lambda(ensure_rgb)
    eval_tf = transforms.Compose(
        [
            to_rgb,
            transforms.Resize(int(round(img_size * 256 / 224))),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )

    if aug_preset == "none":
        return eval_tf, eval_tf

    extra_pil: list[Any] = []
    if float(vertical_flip_p) > 0.0:
        extra_pil.append(transforms.RandomVerticalFlip(p=float(vertical_flip_p)))
    if float(perspective_p) > 0.0:
        extra_pil.append(transforms.RandomPerspective(distortion_scale=0.3, p=float(perspective_p)))
    if float(elastic_p) > 0.0:
        extra_pil.append(transforms.RandomApply([transforms.ElasticTransform(alpha=50.0, sigma=5.0)], p=float(elastic_p)))

    if aug_preset == "light":
        train_tf = transforms.Compose(
            [
                to_rgb,
                transforms.RandomResizedCrop(img_size, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
                transforms.RandomHorizontalFlip(p=0.5),
                *extra_pil,
                transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.01),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        return train_tf, eval_tf

    if aug_preset == "baseline":
        train_tf = transforms.Compose(
            [
                to_rgb,
                transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
                transforms.RandomHorizontalFlip(p=0.5),
                *extra_pil,
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
                transforms.RandomRotation(degrees=10),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        return train_tf, eval_tf

    if aug_preset == "strong":
        train_tf = transforms.Compose(
            [
                to_rgb,
                transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0), ratio=(0.85, 1.15)),
                transforms.RandomHorizontalFlip(p=0.5),
                *extra_pil,
                transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.02),
                transforms.RandomRotation(degrees=10),
                RandomJPEGCompression(p=0.3, quality=(40, 95)),
                transforms.RandomApply([transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.1),
                transforms.ToTensor(),
                RandomGaussianNoise(p=0.2, sigma=(0.0, 0.03)),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
                transforms.RandomErasing(p=0.1, scale=(0.02, 0.1), ratio=(0.3, 3.3), value="random"),
            ]
        )
        return train_tf, eval_tf

    fail(f"Unknown aug_preset: {aug_preset!r}")
    raise AssertionError("unreachable")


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


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: torch.utils.data.DataLoader, device: torch.device, num_classes: int) -> dict[str, Any]:
    model.eval()
    y_true: list[int] = []
    y_pred: list[int] = []

    for images, targets in loader:
        images = images.to(device)
        targets = targets.to(device)
        logits = model(images)
        preds = logits.argmax(dim=1)
        y_true.extend(targets.detach().cpu().tolist())
        y_pred.extend(preds.detach().cpu().tolist())

    cm = confusion_matrix(y_true, y_pred, num_classes=num_classes)
    recalls = per_class_recall_from_confusion(cm)

    metrics = {
        "num_samples": len(y_true),
        "accuracy": accuracy_from_confusion(cm),
        "macro_f1": macro_f1_from_confusion(cm),
        "balanced_accuracy": balanced_accuracy_from_confusion(cm),
        "per_class_recall": recalls,
        "within_1_accuracy": within_one_accuracy(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "qwk": quadratic_weighted_kappa_from_confusion(cm),
        "confusion_matrix": cm,
    }
    return metrics


def write_confusion_csv(path: Path, cm: list[list[int]], labels: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = confusion_to_csv_rows(cm, labels=labels)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerows(rows)


def main() -> int:
    try:
        import timm  # noqa: WPS433
    except ModuleNotFoundError:
        fail('Missing dependency: "timm". Install with: python -m pip install timm')

    args = parse_args()
    if int(args.freeze_backbone_epochs) < 0:
        fail("--freeze-backbone-epochs must be >= 0")
    if float(args.mixup_alpha) < 0.0:
        fail("--mixup-alpha must be >= 0")
    if float(args.cutmix_alpha) < 0.0:
        fail("--cutmix-alpha must be >= 0")
    if not (0.0 <= float(args.mixing_prob) <= 1.0):
        fail("--mixing-prob must be in [0,1]")
    if not (0.0 <= float(args.vertical_flip_p) <= 1.0):
        fail("--vertical-flip-p must be in [0,1]")
    if not (0.0 <= float(args.perspective_p) <= 1.0):
        fail("--perspective-p must be in [0,1]")
    if not (0.0 <= float(args.elastic_p) <= 1.0):
        fail("--elastic-p must be in [0,1]")

    lr_head = float(args.lr_head) if args.lr_head is not None else float(args.lr)
    lr_backbone = float(args.lr_backbone) if args.lr_backbone is not None else (lr_head * 0.1)

    device_str = pick_device(args.device)
    device = torch.device(device_str)

    set_seed(int(args.seed))

    data_root = Path(args.data_root)
    if not data_root.is_absolute():
        data_root = (REPO_ROOT / data_root).resolve()

    train_dir = data_root / "train"
    valid_dir = data_root / "valid"
    test_dir = data_root / "test"

    train_tf, eval_tf = build_transforms(
        args.img_size,
        args.aug_preset,
        vertical_flip_p=float(args.vertical_flip_p),
        perspective_p=float(args.perspective_p),
        elastic_p=float(args.elastic_p),
    )
    train_ds = load_split_dataset(train_dir, train_tf)
    valid_ds = load_split_dataset(valid_dir, eval_tf)
    test_ds = load_split_dataset(test_dir, eval_tf)
    class_names = validate_classes(train_ds, valid_ds, test_ds)

    train_loader = torch.utils.data.DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device_str != "cpu"),
    )
    valid_loader = torch.utils.data.DataLoader(
        valid_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device_str != "cpu"),
    )
    test_loader = torch.utils.data.DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device_str != "cpu"),
    )

    num_classes = len(class_names)
    try:
        model = timm.create_model(args.backbone, pretrained=True, num_classes=num_classes)
    except RuntimeError as e:
        fail(f"Failed to create model {args.backbone!r} with pretrained weights: {e}")
    model.to(device)

    class_weights: torch.Tensor | None = None
    if args.class_weighting == "inverse":
        class_weights = inverse_frequency_class_weights(train_ds.targets, num_classes=num_classes).to(device)

    if args.loss == "ce":
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=float(args.label_smoothing))
    elif args.loss == "focal":
        if float(args.label_smoothing) != 0.0:
            print("WARN: --label-smoothing is ignored when --loss focal", file=sys.stderr)

        def criterion(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:  # type: ignore[misc]
            return focal_loss(logits, targets, gamma=float(args.focal_gamma), weight=class_weights)

    else:
        fail(f"Unknown loss: {args.loss!r}")

    head_params, backbone_params = _split_head_backbone_params(model)
    if head_params and backbone_params:
        optimizer = torch.optim.AdamW(
            [
                {"params": backbone_params, "lr": lr_backbone},
                {"params": head_params, "lr": lr_head},
            ],
            weight_decay=float(args.weight_decay),
        )
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr_head, weight_decay=float(args.weight_decay))

    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = (REPO_ROOT / out_root).resolve()
    out_dir = (out_root / run_id).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = RunConfig(
        data_root=str(data_root.relative_to(REPO_ROOT) if data_root.is_relative_to(REPO_ROOT) else data_root),
        backbone=str(args.backbone),
        img_size=int(args.img_size),
        aug_preset=str(args.aug_preset),
        mixup_alpha=float(args.mixup_alpha),
        cutmix_alpha=float(args.cutmix_alpha),
        mixing_prob=float(args.mixing_prob),
        vertical_flip_p=float(args.vertical_flip_p),
        perspective_p=float(args.perspective_p),
        elastic_p=float(args.elastic_p),
        freeze_backbone_epochs=int(args.freeze_backbone_epochs),
        freeze_bn_running_stats=bool(args.freeze_bn_running_stats),
        loss=str(args.loss),
        class_weighting=str(args.class_weighting),
        focal_gamma=float(args.focal_gamma),
        batch_size=int(args.batch_size),
        epochs=int(args.epochs),
        lr_head=float(lr_head),
        lr_backbone=float(lr_backbone),
        weight_decay=float(args.weight_decay),
        label_smoothing=float(args.label_smoothing),
        seed=int(args.seed),
        num_workers=int(args.num_workers),
        device=device_str,
    )
    (out_dir / "run_metadata.json").write_text(
        json.dumps(
            {
                "created_at": utc_now_iso(),
                "config": asdict(cfg),
                "python": sys.version.replace("\n", " "),
                "platform": platform.platform(),
                "torch": torch.__version__,
                "timm": timm.__version__,
                "classes": class_names,
                "sizes": {
                    "train": len(train_ds),
                    "valid": len(valid_ds),
                    "test": len(test_ds),
                },
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    best_f1 = -1.0
    best_epoch = -1
    best_path = out_dir / "checkpoint_best.pt"

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        if cfg.freeze_bn_running_stats:
            _freeze_bn_running_stats(model)

        if cfg.freeze_backbone_epochs and head_params and backbone_params and epoch <= cfg.freeze_backbone_epochs:
            _set_requires_grad(backbone_params, False)
            _set_requires_grad(head_params, True)
        elif cfg.freeze_backbone_epochs and head_params and backbone_params and epoch == cfg.freeze_backbone_epochs + 1:
            _set_requires_grad(backbone_params, True)

        running = 0.0
        count = 0
        for images, targets in train_loader:
            images = images.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            use_mixing = (float(cfg.mixing_prob) > 0.0) and (float(cfg.mixup_alpha) > 0.0 or float(cfg.cutmix_alpha) > 0.0)
            if use_mixing and images.size(0) >= 2 and random.random() < float(cfg.mixing_prob):
                if float(cfg.mixup_alpha) > 0.0 and float(cfg.cutmix_alpha) > 0.0:
                    do_cutmix = random.random() < 0.5
                else:
                    do_cutmix = float(cfg.cutmix_alpha) > 0.0

                if do_cutmix:
                    mixed, y_a, y_b, lam = cutmix_batch(images, targets, alpha=float(cfg.cutmix_alpha))
                else:
                    mixed, y_a, y_b, lam = mixup_batch(images, targets, alpha=float(cfg.mixup_alpha))

                logits = model(mixed)
                loss = (float(lam) * criterion(logits, y_a)) + ((1.0 - float(lam)) * criterion(logits, y_b))
            else:
                logits = model(images)
                loss = criterion(logits, targets)
            loss.backward()
            optimizer.step()

            running += float(loss.detach().cpu()) * images.size(0)
            count += images.size(0)

        train_loss = running / count if count else 0.0
        valid_metrics = evaluate(model, valid_loader, device, num_classes=num_classes)
        valid_f1 = float(valid_metrics["macro_f1"])
        valid_acc = float(valid_metrics["accuracy"])

        print(f"epoch {epoch:03d} | train_loss={train_loss:.4f} | valid_acc={valid_acc:.4f} | valid_macro_f1={valid_f1:.4f}")

        if valid_f1 > best_f1:
            best_f1 = valid_f1
            best_epoch = epoch
            torch.save(
                {
                    "config": asdict(cfg),
                    "epoch": epoch,
                    "valid_metrics": valid_metrics,
                    "model_state_dict": model.state_dict(),
                    "classes": class_names,
                },
                best_path,
            )

    # Final eval: load best checkpoint
    ckpt = torch.load(best_path, map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    valid_metrics = evaluate(model, valid_loader, device, num_classes=num_classes)
    test_metrics = evaluate(model, test_loader, device, num_classes=num_classes)

    write_confusion_csv(out_dir / "confusion_valid.csv", valid_metrics["confusion_matrix"], class_names)
    write_confusion_csv(out_dir / "confusion_test.csv", test_metrics["confusion_matrix"], class_names)

    metrics_out = {
        "run_id": run_id,
        "best_epoch": best_epoch,
        "config": asdict(cfg),
        "valid": {k: v for k, v in valid_metrics.items() if k != "confusion_matrix"},
        "test": {k: v for k, v in test_metrics.items() if k != "confusion_matrix"},
    }
    (out_dir / "baseline_metrics.json").write_text(json.dumps(metrics_out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print("Done.")
    print(f"- out: {out_dir.relative_to(REPO_ROOT) if out_dir.is_relative_to(REPO_ROOT) else out_dir}")
    print(f"- best_epoch: {best_epoch}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
