from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.datasets.dataset_tools import (
    compute_dhash_hex,
    dhash_clusters,
    hamming_distance_hex,
    infer_split_label_from_relpath,
    parse_label_int,
)


def _write_image(path: Path, *, color: tuple[int, int, int] = (0, 0, 0)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = Image.new("RGB", (32, 32), color=color)
    im.save(path, format="JPEG", quality=95)


def _write_gradient_image(path: Path, *, reverse: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    gray = Image.new("L", (32, 32))
    for x in range(32):
        v = int(round(255 * x / 31))
        if reverse:
            v = 255 - v
        for y in range(32):
            gray.putpixel((x, y), v)
    im = gray.convert("RGB")
    im.save(path, format="JPEG", quality=95)


def test_parse_label_int_variants() -> None:
    assert parse_label_int("Type-1") == 1
    assert parse_label_int("Type 7") == 7
    assert parse_label_int("type6") == 6
    assert parse_label_int("Mixed") is None
    assert parse_label_int("Other") is None


def test_infer_split_label_from_relpath() -> None:
    split, label = infer_split_label_from_relpath("train/Type-3/abc.jpg")
    assert split == "train"
    assert label == "Type-3"

    split, label = infer_split_label_from_relpath("Training/Type 2/x.png")
    assert split is None
    assert label == "Type 2"


def test_dhash_and_hamming_distance() -> None:
    im1 = Image.new("RGB", (64, 64), color=(0, 0, 0))
    im2 = Image.new("RGB", (64, 64), color=(255, 255, 255))
    h1 = compute_dhash_hex(im1, hash_size=8)
    h2 = compute_dhash_hex(im2, hash_size=8)
    assert len(h1) == 16
    assert h1 == h2
    assert hamming_distance_hex("0" * 16, "f" * 16) == 64


def test_dhash_clusters_union_by_sha256() -> None:
    from scripts.datasets.dataset_tools import ManifestRow

    rows = [
        ManifestRow(
            relpath="train/Type-1/a.jpg",
            split="train",
            label="Type-1",
            label_int=1,
            sha256="deadbeef",
            dhash="0" * 16,
            width=32,
            height=32,
            format="JPEG",
            mode="RGB",
            has_exif=False,
            source_dataset=None,
            source_relpath=None,
            error=None,
        ),
        ManifestRow(
            relpath="test/Type-1/b.jpg",
            split="test",
            label="Type-1",
            label_int=1,
            sha256="deadbeef",
            dhash="f" * 16,
            width=32,
            height=32,
            format="JPEG",
            mode="RGB",
            has_exif=False,
            source_dataset=None,
            source_relpath=None,
            error=None,
        ),
    ]

    cluster_ids, clusters = dhash_clusters(rows, threshold=0, union_by_sha256=True)
    assert len(clusters) == 1
    assert cluster_ids[0] == cluster_ids[1]


def test_check_dataset_leakage_detects_sha256_cross_split(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"

    # Exact duplicate across splits
    _write_image(dataset_root / "train/Type-1/a.jpg", color=(10, 20, 30))
    (dataset_root / "test/Type-1").mkdir(parents=True, exist_ok=True)
    shutil.copy2(dataset_root / "train/Type-1/a.jpg", dataset_root / "test/Type-1/b.jpg")

    report_path = tmp_path / "report.json"

    cmd = [
        sys.executable,
        "scripts/datasets/check_dataset_leakage.py",
        "--root",
        str(dataset_root),
        "--out",
        str(report_path),
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert proc.returncode == 1, proc.stdout + proc.stderr

    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["fail"] is True
    assert "sha256_cross_split_duplicates" in report["fail_reasons"]


def test_resplit_keeps_duplicate_cluster_in_one_split(tmp_path: Path) -> None:
    dataset_root = tmp_path / "dataset"
    _write_gradient_image(dataset_root / "train/Type-1/dup1.jpg", reverse=True)
    (dataset_root / "test/Type-1").mkdir(parents=True, exist_ok=True)
    shutil.copy2(dataset_root / "train/Type-1/dup1.jpg", dataset_root / "test/Type-1/dup2.jpg")

    _write_gradient_image(dataset_root / "train/Type-2/c.jpg", reverse=False)
    _write_gradient_image(dataset_root / "train/Type-2/d.jpg", reverse=False)

    splits_path = tmp_path / "splits.json"
    cmd = [
        sys.executable,
        "scripts/datasets/resplit_dataset_stratified_group.py",
        "--root",
        str(dataset_root),
        "--out-splits",
        str(splits_path),
        "--ratios",
        "0.5",
        "0.25",
        "0.25",
        "--seed",
        "123",
        "--dhash-threshold",
        "0",
        "--force",
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stdout + proc.stderr

    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    assert splits["train/Type-1/dup1.jpg"] == splits["test/Type-1/dup2.jpg"]
