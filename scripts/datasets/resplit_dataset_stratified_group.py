from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Literal

# Allow running from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.datasets.dataset_tools import (  # noqa: E402
    SPLITS,
    build_manifest_rows,
    dhash_clusters,
    fail,
    link_or_copy_file,
    read_manifest,
    safe_rmtree,
    utc_now_iso,
)


DEFAULT_ROOT = Path("data/processed/bristol-roboflow-merged")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Resplit dataset with Stratified Group Split (dup clusters as groups).")
    parser.add_argument(
        "--root",
        default=str(DEFAULT_ROOT),
        help=f'Dataset root directory (default: "{DEFAULT_ROOT}")',
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Manifest path (.csv/.jsonl/.parquet). If omitted, build in-memory manifest from --root.",
    )
    parser.add_argument(
        "--ratios",
        nargs=3,
        type=float,
        metavar=("TRAIN", "VALID", "TEST"),
        default=(0.8, 0.1, 0.1),
        help="Split ratios for train/valid/test (default: 0.8 0.1 0.1).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for deterministic assignment (default: 42).",
    )
    parser.add_argument(
        "--dhash-threshold",
        type=int,
        default=6,
        help="Hamming distance threshold for near-duplicate clustering (default: 6).",
    )
    parser.add_argument(
        "--allow-label-conflicts",
        action="store_true",
        help="Allow clusters containing multiple labels (default: fail-fast).",
    )
    parser.add_argument(
        "--out-splits",
        default="splits.json",
        help='Output splits mapping path. If relative, it is relative to --root. (default: "splits.json")',
    )
    parser.add_argument(
        "--materialize-out",
        default=None,
        help="Optional: output directory to materialize a new dataset tree with the new splits.",
    )
    parser.add_argument(
        "--mode",
        choices=["copy", "symlink", "hardlink"],
        default="copy",
        help='When materializing, how to place files (default: "copy").',
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting outputs (splits file and materialized directory).",
    )
    return parser.parse_args()


def _validate_ratios(ratios: tuple[float, float, float]) -> None:
    train_r, valid_r, test_r = ratios
    if train_r <= 0 or valid_r < 0 or test_r < 0:
        fail("--ratios must be non-negative and train must be > 0")
    s = train_r + valid_r + test_r
    if abs(s - 1.0) > 1e-6:
        fail(f"--ratios must sum to 1.0 (got {s})")


def _choose_split(
    *,
    size: int,
    targets: dict[str, float],
    current: dict[str, int],
) -> str:
    best_split = "train"
    best_score: float | None = None
    for split in SPLITS:
        score = abs((current[split] + size) - targets[split])
        if best_score is None or score < best_score or (score == best_score and split < best_split):
            best_score = score
            best_split = split
    return best_split


def _dest_relpath(relpath: str, new_split: str) -> Path:
    src_rel = Path(relpath)
    parts = src_rel.parts
    if parts and parts[0] in SPLITS:
        return Path(new_split, *parts[1:])
    if parts and parts[0].lower() == "training":
        return Path(new_split, *parts[1:])
    return Path(new_split, *parts)


def _fmt_path(path: Path | None) -> str | None:
    if path is None:
        return None
    if path.is_relative_to(REPO_ROOT):
        return str(path.relative_to(REPO_ROOT))
    return str(path)


def main() -> int:
    args = parse_args()
    ratios = tuple(args.ratios)
    _validate_ratios(ratios)

    dataset_root = Path(args.root)
    if not dataset_root.is_absolute():
        dataset_root = (REPO_ROOT / dataset_root).resolve()

    out_splits = Path(args.out_splits)
    if not out_splits.is_absolute():
        out_splits = (dataset_root / out_splits).resolve()

    if out_splits.exists() and not args.force:
        fail(f"Output already exists: {out_splits} (use --force to overwrite)")

    if args.manifest:
        manifest_path = Path(args.manifest)
        if not manifest_path.is_absolute():
            manifest_path = (REPO_ROOT / manifest_path).resolve()
        rows = read_manifest(manifest_path)
    else:
        manifest_path = None
        rows = build_manifest_rows(dataset_root)

    if not rows:
        fail("Empty manifest.")

    cluster_ids, clusters = dhash_clusters(rows, threshold=args.dhash_threshold, union_by_sha256=True)

    # Build groups (clusters) with label distributions.
    cluster_label_counts: dict[int, dict[int, int]] = {}
    cluster_size: dict[int, int] = {}
    label_totals: dict[int, int] = defaultdict(int)
    label_conflict_clusters: list[int] = []

    for cluster_id, idxs in clusters.items():
        counts: dict[int, int] = defaultdict(int)
        for i in idxs:
            label_int = rows[i].label_int
            if label_int is None:
                fail(f"Missing label_int for row: {rows[i].relpath}")
            counts[label_int] += 1
        if len(counts) > 1:
            label_conflict_clusters.append(cluster_id)
        cluster_label_counts[cluster_id] = dict(counts)
        cluster_size[cluster_id] = len(idxs)
        for label_int, cnt in counts.items():
            label_totals[label_int] += cnt

    if label_conflict_clusters and not args.allow_label_conflicts:
        fail(
            f"Found {len(label_conflict_clusters)} label-conflict clusters. "
            "Review via scripts/datasets/check_dataset_leakage.py --emit-csv, or rerun with --allow-label-conflicts."
        )

    rng = random.Random(args.seed)

    cluster_to_split: dict[int, str] = {}
    split_totals = {s: 0 for s in SPLITS}

    labels = sorted(label_totals)

    # Targets (per label, per split)
    targets: dict[str, dict[int, float]] = {s: {} for s in SPLITS}
    for label_int in labels:
        total = label_totals[label_int]
        targets["train"][label_int] = total * ratios[0]
        targets["valid"][label_int] = total * ratios[1]
        targets["test"][label_int] = total * ratios[2]

    current_by_split: dict[str, dict[int, int]] = {s: defaultdict(int) for s in SPLITS}

    cluster_list = sorted(clusters.keys())
    rng.shuffle(cluster_list)
    cluster_list.sort(key=lambda cid: cluster_size[cid], reverse=True)

    for cid in cluster_list:
        size = cluster_size[cid]
        counts = cluster_label_counts[cid]

        best_split = "train"
        best_score: float | None = None
        for split in SPLITS:
            score = 0.0
            for split2 in SPLITS:
                for label_int in labels:
                    new_count = current_by_split[split2][label_int]
                    if split2 == split:
                        new_count += counts.get(label_int, 0)
                    score += (new_count - targets[split2][label_int]) ** 2
            if best_score is None or score < best_score or (score == best_score and split < best_split):
                best_score = score
                best_split = split

        cluster_to_split[cid] = best_split
        split_totals[best_split] += size
        for label_int, cnt in counts.items():
            current_by_split[best_split][label_int] += cnt

    splits_map: dict[str, str] = {}
    for idx, row in enumerate(rows):
        cid = cluster_ids[idx]
        split = cluster_to_split[cid]
        splits_map[row.relpath] = split

    out_splits.parent.mkdir(parents=True, exist_ok=True)
    out_splits.write_text(json.dumps(splits_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    resplit_meta = {
        "created_at": utc_now_iso(),
        "dataset_root": _fmt_path(dataset_root),
        "manifest_path": _fmt_path(manifest_path),
        "seed": args.seed,
        "ratios": {"train": ratios[0], "valid": ratios[1], "test": ratios[2]},
        "dhash_threshold": args.dhash_threshold,
        "num_rows": len(rows),
        "num_clusters": len(clusters),
        "label_conflict_clusters": len(label_conflict_clusters),
        "label_totals": dict(sorted(label_totals.items())),
        "split_totals": split_totals,
    }
    meta_path = out_splits.with_name("_RESPLIT_METADATA.json")
    meta_path.write_text(json.dumps(resplit_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.materialize_out:
        out_dir = Path(args.materialize_out)
        if not out_dir.is_absolute():
            out_dir = (REPO_ROOT / out_dir).resolve()
        if out_dir.exists():
            if not args.force:
                fail(f"Output directory already exists: {out_dir} (use --force to overwrite)")
            safe_rmtree(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        mode: Literal["copy", "symlink", "hardlink"] = args.mode

        for row in rows:
            assigned = splits_map[row.relpath]
            src = dataset_root / row.relpath
            dst_rel = _dest_relpath(row.relpath, assigned)
            dst = out_dir / dst_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            link_or_copy_file(src, dst, mode=mode)

        print(f"- materialized: {_fmt_path(out_dir)}")

    print("Done.")
    print(f"- created_at: {resplit_meta['created_at']}")
    print(f"- clusters: {len(clusters)}")
    print(f"- totals: {split_totals}")
    print(f"- splits: {out_splits.relative_to(dataset_root) if out_splits.is_relative_to(dataset_root) else out_splits}")
    print(f"- meta: {meta_path.relative_to(dataset_root) if meta_path.is_relative_to(dataset_root) else meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
