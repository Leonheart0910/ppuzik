from __future__ import annotations

import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image
from PIL import ImageDraw

from scripts.datasets.dataset_tools import compute_dhash_hex, open_image_for_hashing


def _make_pattern_image(pattern: int) -> Image.Image:
    im = Image.new("RGB", (64, 64), color=(255, 255, 255))
    draw = ImageDraw.Draw(im)
    if pattern == 1:
        draw.rectangle((16, 16, 47, 47), fill=(0, 0, 0))
    elif pattern == 2:
        draw.rectangle((0, 0, 31, 31), fill=(0, 0, 0))
    else:
        raise ValueError("unsupported pattern")
    return im


def _write_png(path: Path, *, pattern: int, compress_level: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = _make_pattern_image(pattern)
    im.save(path, format="PNG", compress_level=compress_level)


def _write_jpeg(path: Path, *, pattern: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    im = _make_pattern_image(pattern)
    im.save(path, format="JPEG", quality=95)


def _read_metadata_rows(path: Path) -> list[dict[str, str]]:
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return list(reader)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _prepare_inputs(tmp_path: Path) -> tuple[Path, Path, Path]:
    roboflow_root = tmp_path / "roboflow"
    kaggle_bristol_root = tmp_path / "kaggle_bristol"
    dmoneyballer_root = tmp_path / "dmoneyballer"

    # Two images with identical pixel content but different encodings/settings,
    # so sha256 differs while dHash matches -> label-conflict cluster.
    p1 = roboflow_root / "Type-1" / "same.png"
    p2 = kaggle_bristol_root / "Type-2" / "same.png"
    _write_png(p1, pattern=1, compress_level=0)
    _write_png(p2, pattern=1, compress_level=9)

    # A non-conflicting sample.
    p3 = dmoneyballer_root / "Type-3" / "other.jpg"
    _write_jpeg(p3, pattern=2)

    im1 = open_image_for_hashing(p1)
    im2 = open_image_for_hashing(p2)
    im3 = open_image_for_hashing(p3)
    try:
        h1 = compute_dhash_hex(im1, hash_size=8)
        h2 = compute_dhash_hex(im2, hash_size=8)
        h3 = compute_dhash_hex(im3, hash_size=8)
        assert h1 == h2
        assert h3 != h1
    finally:
        im1.close()
        im2.close()
        im3.close()

    return roboflow_root, kaggle_bristol_root, dmoneyballer_root


@pytest.mark.parametrize("policy,expected_rows,expect_leakage_pass", [("drop", 1, True), ("keep", 3, False)])
def test_prepare_global_dataset_label_conflict_policy(tmp_path: Path, policy: str, expected_rows: int, expect_leakage_pass: bool) -> None:
    roboflow_root, kaggle_bristol_root, dmoneyballer_root = _prepare_inputs(tmp_path)
    out_dir = tmp_path / f"out_{policy}"

    script = Path(__file__).resolve().parents[1] / "scripts" / "datasets" / "prepare_bristol_global_dataset.py"
    r = subprocess.run(
        [
            sys.executable,
            str(script),
            "--roboflow-root",
            str(roboflow_root),
            "--kaggle-bristol-root",
            str(kaggle_bristol_root),
            "--dmoneyballer-root",
            str(dmoneyballer_root),
            "--out",
            str(out_dir),
            "--mode",
            "copy",
            "--ratios",
            "1",
            "0",
            "0",
            "--seed",
            "0",
            "--dhash-threshold",
            "0",
            "--label-conflict-policy",
            policy,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode == 0, r.stderr

    conflicts_csv = out_dir / "_LABEL_CONFLICTS.csv"
    assert conflicts_csv.exists()

    meta = _read_json(out_dir / "_PREPARE_METADATA.json")
    assert meta["label_conflict_policy"] == policy
    assert meta["label_conflict_clusters"] == 1
    assert meta["label_conflict_images"] == 2

    rows = _read_metadata_rows(out_dir / "metadata.csv")
    assert len(rows) == expected_rows

    leakage = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "scripts" / "datasets" / "check_dataset_leakage.py"),
            "--root",
            str(out_dir),
            "--dhash-threshold",
            "0",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert (leakage.returncode == 0) is expect_leakage_pass, leakage.stderr


def test_prepare_global_dataset_label_conflict_policy_fail(tmp_path: Path) -> None:
    roboflow_root, kaggle_bristol_root, dmoneyballer_root = _prepare_inputs(tmp_path)
    out_dir = tmp_path / "out_fail"

    script = Path(__file__).resolve().parents[1] / "scripts" / "datasets" / "prepare_bristol_global_dataset.py"
    r = subprocess.run(
        [
            sys.executable,
            str(script),
            "--roboflow-root",
            str(roboflow_root),
            "--kaggle-bristol-root",
            str(kaggle_bristol_root),
            "--dmoneyballer-root",
            str(dmoneyballer_root),
            "--out",
            str(out_dir),
            "--mode",
            "copy",
            "--ratios",
            "1",
            "0",
            "0",
            "--seed",
            "0",
            "--dhash-threshold",
            "0",
            "--label-conflict-policy",
            "fail",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert r.returncode != 0
    assert (out_dir / "_LABEL_CONFLICTS.csv").exists()
    meta = _read_json(out_dir / "_PREPARE_METADATA.json")
    assert meta["aborted"] is True
