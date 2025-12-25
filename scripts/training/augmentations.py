from __future__ import annotations

import random
from dataclasses import dataclass
from io import BytesIO
from typing import Tuple

import torch
from PIL import Image


@dataclass(frozen=True)
class RandomJPEGCompression:
    p: float = 0.3
    quality: Tuple[int, int] = (40, 95)

    def __call__(self, img: Image.Image) -> Image.Image:
        if self.p <= 0:
            return img
        if self.p >= 1 or random.random() < self.p:
            qmin, qmax = self.quality
            qmin, qmax = int(qmin), int(qmax)
            if qmin > qmax:
                qmin, qmax = qmax, qmin
            q = random.randint(qmin, qmax)

            if not isinstance(img, Image.Image):
                raise TypeError(f"RandomJPEGCompression expects a PIL.Image, got: {type(img)!r}")

            rgb = img.convert("RGB") if img.mode != "RGB" else img
            buf = BytesIO()
            rgb.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            out = Image.open(buf)
            try:
                return out.convert("RGB")
            finally:
                out.close()
        return img


@dataclass(frozen=True)
class RandomGaussianNoise:
    p: float = 0.2
    sigma: Tuple[float, float] = (0.0, 0.03)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if self.p <= 0:
            return x
        if self.p < 1 and random.random() >= self.p:
            return x

        if not isinstance(x, torch.Tensor):
            raise TypeError(f"RandomGaussianNoise expects a torch.Tensor, got: {type(x)!r}")

        smin, smax = float(self.sigma[0]), float(self.sigma[1])
        if smin > smax:
            smin, smax = smax, smin
        sigma = random.uniform(smin, smax)
        if sigma <= 0:
            return x

        noise = torch.randn_like(x) * sigma
        return torch.clamp(x + noise, 0.0, 1.0)


def _sample_beta(alpha: float) -> float:
    a = float(alpha)
    if a <= 0.0:
        return 1.0
    dist = torch.distributions.Beta(a, a)
    return float(dist.sample().item())


def mixup_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Return (mixed_images, targets_a, targets_b, lam)."""
    if float(alpha) <= 0.0:
        return images, targets, targets, 1.0
    if images.ndim != 4:
        raise ValueError(f"mixup_batch expects images of shape (B,C,H,W); got {tuple(images.shape)}")
    if targets.ndim != 1:
        raise ValueError(f"mixup_batch expects targets of shape (B,); got {tuple(targets.shape)}")
    batch = int(images.shape[0])
    if batch < 2:
        return images, targets, targets, 1.0

    lam = _sample_beta(float(alpha))
    index = torch.randperm(batch, device=images.device)
    mixed = (lam * images) + ((1.0 - lam) * images[index])
    return mixed, targets, targets[index], float(lam)


def cutmix_batch(
    images: torch.Tensor,
    targets: torch.Tensor,
    *,
    alpha: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """Return (mixed_images, targets_a, targets_b, lam) with lam adjusted by cut area."""
    if float(alpha) <= 0.0:
        return images, targets, targets, 1.0
    if images.ndim != 4:
        raise ValueError(f"cutmix_batch expects images of shape (B,C,H,W); got {tuple(images.shape)}")
    if targets.ndim != 1:
        raise ValueError(f"cutmix_batch expects targets of shape (B,); got {tuple(targets.shape)}")
    batch, _, h, w = images.shape
    if int(batch) < 2:
        return images, targets, targets, 1.0

    lam = _sample_beta(float(alpha))
    index = torch.randperm(int(batch), device=images.device)

    cut_rat = (1.0 - lam) ** 0.5
    cut_w = int(w * cut_rat)
    cut_h = int(h * cut_rat)

    if cut_w <= 0 or cut_h <= 0:
        return images, targets, targets[index], 1.0

    cx = int(torch.randint(0, int(w), (1,)).item())
    cy = int(torch.randint(0, int(h), (1,)).item())

    x1 = max(cx - cut_w // 2, 0)
    x2 = min(cx + cut_w // 2, int(w))
    y1 = max(cy - cut_h // 2, 0)
    y2 = min(cy + cut_h // 2, int(h))

    if x2 <= x1 or y2 <= y1:
        return images, targets, targets[index], 1.0

    mixed = images.clone()
    mixed[:, :, y1:y2, x1:x2] = images[index, :, y1:y2, x1:x2]

    area = float((x2 - x1) * (y2 - y1))
    lam_adj = 1.0 - (area / float(int(w) * int(h)))
    return mixed, targets, targets[index], float(lam_adj)
