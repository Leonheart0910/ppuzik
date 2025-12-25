from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from PIL import Image

# Allow running from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.datasets.dataset_tools import (  # noqa: E402
    IMAGE_SUFFIXES,
    SPLITS,
    compute_dhash_hex,
    compute_sha256,
    fail,
    infer_split_label_from_relpath,
    link_or_copy_file,
    load_metadata_csv,
    open_image_for_hashing,
    parse_label_int,
    safe_rmtree,
    utc_now_iso,
)


DEFAULT_ROBOFLOW_ROOT = Path("data/processed/bristol-roboflow-merged")
DEFAULT_KAGGLE_BRISTOL_ROOT = Path("data/external/bristol-stool-categorized-photos/Training")
DEFAULT_DMONEYBALLER_ROOT = Path("data/external/dmoneyballer")
DEFAULT_OUT_DIR = Path("data/processed/bristol-global-resplit-v1")


LabelConflictPolicy = Literal["keep", "drop", "fail"]


@dataclass(frozen=True)
class Candidate:
    source_dataset: str
    source_root: Path
    source_relpath: str
    source_abspath: Path
    label_int: int | None
    sha256: str
    dhash: str
    width: int
    height: int
    format: str | None
    suffix: str


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _fmt_path(path: Path) -> str:
    if path.is_relative_to(REPO_ROOT):
        return str(path.relative_to(REPO_ROOT))
    return str(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare a global (Roboflow + Kaggle) Bristol dataset with global dedup + near-dup clustering + resplit.",
    )
    parser.add_argument(
        "--roboflow-root",
        default=str(DEFAULT_ROBOFLOW_ROOT),
        help=f'Roboflow processed dataset root (default: "{DEFAULT_ROBOFLOW_ROOT}")',
    )
    parser.add_argument(
        "--kaggle-bristol-root",
        default=str(DEFAULT_KAGGLE_BRISTOL_ROOT),
        help=f'Kaggle bristol categorized dataset root (default: "{DEFAULT_KAGGLE_BRISTOL_ROOT}")',
    )
    parser.add_argument(
        "--dmoneyballer-root",
        default=str(DEFAULT_DMONEYBALLER_ROOT),
        help=f'Kaggle dmoneyballer root (default: "{DEFAULT_DMONEYBALLER_ROOT}")',
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT_DIR),
        help=f'Output directory (default: "{DEFAULT_OUT_DIR}")',
    )
    parser.add_argument(
        "--mode",
        choices=["copy", "symlink", "hardlink"],
        default="copy",
        help='How to place files into --out (default: "copy")',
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
        "--label-conflict-policy",
        choices=["keep", "drop", "fail"],
        default="keep",
        help="How to handle clusters that contain multiple labels (default: keep).",
    )
    parser.add_argument(
        "--include-mixed",
        action="store_true",
        help="Include Mixed class (default: excluded).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete existing --out directory before writing outputs.",
    )
    return parser.parse_args()


def _validate_ratios(ratios: tuple[float, float, float]) -> None:
    train_r, valid_r, test_r = ratios
    if train_r <= 0 or valid_r < 0 or test_r < 0:
        fail("--ratios must be non-negative and train must be > 0")
    s = train_r + valid_r + test_r
    if abs(s - 1.0) > 1e-6:
        fail(f"--ratios must sum to 1.0 (got {s})")


def _suffix_from_pil_format(fmt: str | None) -> str:
    if not fmt:
        return ".jpg"
    fmt = fmt.upper()
    if fmt == "JPEG":
        return ".jpg"
    if fmt == "PNG":
        return ".png"
    if fmt == "WEBP":
        return ".webp"
    if fmt == "BMP":
        return ".bmp"
    if fmt in {"TIFF", "TIF"}:
        return ".tiff"
    return ".jpg"


def _iter_source_images(source_root: Path) -> list[Path]:
    out: list[Path] = []
    for path in source_root.rglob("*"):
        if not path.is_file():
            continue
        if path.name.startswith("."):
            continue
        if path.name.endswith((".csv", ".json", ".jsonl", ".parquet", ".md")):
            continue
        suffix = path.suffix.lower()
        if suffix in IMAGE_SUFFIXES or suffix == "":
            out.append(path)
    return sorted(out)


def _collect_candidates(
    *,
    source_dataset: str,
    source_root: Path,
    metadata_by_relpath: dict[str, dict[str, str]] | None = None,
    include_mixed: bool,
) -> list[Candidate]:
    candidates: list[Candidate] = []
    for file_path in _iter_source_images(source_root):
        relpath = file_path.relative_to(source_root).as_posix()

        label_str: str | None = None
        meta_source_dataset: str | None = None
        meta_source_relpath: str | None = None

        if metadata_by_relpath is not None:
            meta = metadata_by_relpath.get(relpath)
            if meta:
                label_str = (meta.get("label") or "").strip() or None
                meta_source_dataset = (meta.get("source_dataset") or "").strip() or None
                meta_source_relpath = (meta.get("source_relpath") or "").strip() or None

        if not label_str:
            _, inferred_label = infer_split_label_from_relpath(relpath)
            label_str = inferred_label

        label_int = parse_label_int(label_str)
        if label_int is None and (label_str or "").strip().lower() != "mixed":
            fail(f"Unrecognized label folder name: {label_str!r} (file: {source_root / relpath})")

        if label_int is None and not include_mixed:
            continue

        sha256 = compute_sha256(file_path)
        with Image.open(file_path) as opened:
            fmt = opened.format

        im = open_image_for_hashing(file_path)
        try:
            width, height = im.size
            dhash = compute_dhash_hex(im, hash_size=8)
        finally:
            im.close()

        suffix = file_path.suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            suffix = _suffix_from_pil_format(fmt)

        candidates.append(
            Candidate(
                source_dataset=meta_source_dataset or source_dataset,
                source_root=source_root,
                source_relpath=meta_source_relpath or relpath,
                source_abspath=file_path.resolve(),
                label_int=label_int,
                sha256=sha256,
                dhash=dhash,
                width=width,
                height=height,
                format=fmt,
                suffix=suffix,
            )
        )
    return candidates


def _dedup_by_sha256(candidates: list[Candidate]) -> tuple[list[Candidate], dict[str, list[dict[str, str]]]]:
    sha_to_items: dict[str, list[Candidate]] = defaultdict(list)
    for c in candidates:
        sha_to_items[c.sha256].append(c)

    duplicates: dict[str, list[dict[str, str]]] = {}
    unique: list[Candidate] = []

    def sort_key(c: Candidate) -> tuple[str, str]:
        return (c.source_dataset, c.source_relpath)

    for sha, items in sorted(sha_to_items.items(), key=lambda kv: kv[0]):
        items_sorted = sorted(items, key=sort_key)

        labels = {it.label_int for it in items_sorted}
        if len(labels) != 1:
            fail(
                f"Label conflict for sha256={sha[:12]}: {sorted(labels)}\n"
                + "\n".join([f"- {it.source_dataset}/{it.source_relpath}" for it in items_sorted])
            )

        unique.append(items_sorted[0])

        if len(items_sorted) > 1:
            duplicates[sha] = [
                {
                    "source_dataset": it.source_dataset,
                    "source_root": _fmt_path(it.source_root),
                    "source_relpath": it.source_relpath,
                }
                for it in items_sorted
            ]

    return unique, duplicates


def _dhash_clusters(candidates: list[Candidate], threshold: int) -> tuple[list[int], dict[int, list[int]]]:
    if threshold < 0:
        raise ValueError("threshold must be >= 0")

    n = len(candidates)
    parent = list(range(n))
    rank = [0] * n

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra = find(a)
        rb = find(b)
        if ra == rb:
            return
        if rank[ra] < rank[rb]:
            ra, rb = rb, ra
        parent[rb] = ra
        if rank[ra] == rank[rb]:
            rank[ra] += 1

    dhash_ints = [int(c.dhash, 16) for c in candidates]
    if n > 8000:
        fail(f"Too many items for naive dhash clustering ({n}). Reduce dataset or improve clustering.")

    for i in range(n):
        vi = dhash_ints[i]
        for j in range(i + 1, n):
            if (vi ^ dhash_ints[j]).bit_count() <= threshold:
                union(i, j)

    root_to_cluster: dict[int, int] = {}
    cluster_ids: list[int] = []
    clusters: dict[int, list[int]] = {}
    next_cluster = 0

    for i in range(n):
        root = find(i)
        cluster = root_to_cluster.get(root)
        if cluster is None:
            cluster = next_cluster
            root_to_cluster[root] = cluster
            clusters[cluster] = []
            next_cluster += 1
        cluster_ids.append(cluster)
        clusters[cluster].append(i)

    return cluster_ids, clusters


def _build_label_conflict_rows(
    candidates: list[Candidate],
    clusters: dict[int, list[int]],
) -> tuple[set[int], list[dict[str, object]]]:
    conflict_clusters: set[int] = set()
    rows: list[dict[str, object]] = []

    for cid, idxs in clusters.items():
        labels = sorted({candidates[i].label_int for i in idxs})
        if len(labels) <= 1:
            continue

        conflict_clusters.add(cid)
        label_str = ",".join(str(x) for x in labels)

        for i in idxs:
            c = candidates[i]
            if c.label_int is None:
                label_dir = "Mixed"
            else:
                label_dir = f"Type-{c.label_int}"

            rows.append(
                {
                    "cluster_id": cid,
                    "size": len(idxs),
                    "labels": label_str,
                    "label": label_dir,
                    "sha256": c.sha256,
                    "dhash": c.dhash,
                    "source_dataset": c.source_dataset,
                    "source_root": _fmt_path(c.source_root),
                    "source_relpath": c.source_relpath,
                }
            )

    return conflict_clusters, rows


def _write_label_conflicts_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "cluster_id",
                "size",
                "labels",
                "label",
                "sha256",
                "dhash",
                "source_dataset",
                "source_root",
                "source_relpath",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def _assign_splits_stratified_group(
    *,
    candidates: list[Candidate],
    cluster_ids: list[int],
    clusters: dict[int, list[int]],
    ratios: tuple[float, float, float],
    seed: int,
) -> dict[int, str]:
    import random

    labels = sorted({c.label_int for c in candidates if c.label_int is not None})
    if labels != [1, 2, 3, 4, 5, 6, 7]:
        missing = [x for x in range(1, 8) if x not in labels]
        if missing:
            print(f"WARN: Missing labels in input: {missing}", file=sys.stderr)

    cluster_label_counts: dict[int, dict[int, int]] = {}
    label_totals: dict[int, int] = defaultdict(int)
    cluster_size: dict[int, int] = {}

    for cluster_id, idxs in clusters.items():
        counts: dict[int, int] = defaultdict(int)
        for i in idxs:
            li = candidates[i].label_int
            if li is None:
                continue
            counts[li] += 1
            label_totals[li] += 1
        cluster_label_counts[cluster_id] = dict(counts)
        cluster_size[cluster_id] = len(idxs)

    targets: dict[str, dict[int, float]] = {s: {} for s in SPLITS}
    for li, total in label_totals.items():
        targets["train"][li] = total * ratios[0]
        targets["valid"][li] = total * ratios[1]
        targets["test"][li] = total * ratios[2]

    current_by_split: dict[str, dict[int, int]] = {s: defaultdict(int) for s in SPLITS}

    rng = random.Random(seed)
    cluster_list = sorted(clusters.keys())
    rng.shuffle(cluster_list)
    cluster_list.sort(key=lambda cid: cluster_size[cid], reverse=True)

    cluster_to_split: dict[int, str] = {}

    for cid in cluster_list:
        counts = cluster_label_counts[cid]
        best_split = "train"
        best_score: float | None = None

        for split in SPLITS:
            score = 0.0
            for split2 in SPLITS:
                for li in label_totals:
                    new_count = current_by_split[split2][li]
                    if split2 == split:
                        new_count += counts.get(li, 0)
                    score += (new_count - targets[split2][li]) ** 2
            if best_score is None or score < best_score or (score == best_score and split < best_split):
                best_score = score
                best_split = split

        cluster_to_split[cid] = best_split
        for li, cnt in counts.items():
            current_by_split[best_split][li] += cnt

    return cluster_to_split


def main() -> int:
    args = parse_args()
    ratios = tuple(args.ratios)
    _validate_ratios(ratios)

    root = repo_root()

    roboflow_root = Path(args.roboflow_root)
    if not roboflow_root.is_absolute():
        roboflow_root = (root / roboflow_root).resolve()
    kaggle_bristol_root = Path(args.kaggle_bristol_root)
    if not kaggle_bristol_root.is_absolute():
        kaggle_bristol_root = (root / kaggle_bristol_root).resolve()
    dmoneyballer_root = Path(args.dmoneyballer_root)
    if not dmoneyballer_root.is_absolute():
        dmoneyballer_root = (root / dmoneyballer_root).resolve()

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = (root / out_dir).resolve()

    if out_dir.exists():
        if not args.force:
            fail(f"Output directory already exists: {out_dir} (use --force to overwrite)")
        safe_rmtree(out_dir)

    if not roboflow_root.exists():
        fail(f"Missing roboflow root: {roboflow_root}")
    if not kaggle_bristol_root.exists():
        fail(f"Missing kaggle bristol root: {kaggle_bristol_root}")
    if not dmoneyballer_root.exists():
        fail(f"Missing dmoneyballer root: {dmoneyballer_root}")

    print("Collecting candidates...")
    roboflow_meta = load_metadata_csv(roboflow_root)
    candidates: list[Candidate] = []
    candidates.extend(
        _collect_candidates(
            source_dataset="roboflow_processed",
            source_root=roboflow_root,
            metadata_by_relpath=roboflow_meta,
            include_mixed=args.include_mixed,
        )
    )
    candidates.extend(
        _collect_candidates(
            source_dataset="kaggle_bristol_categorized",
            source_root=kaggle_bristol_root,
            metadata_by_relpath=None,
            include_mixed=args.include_mixed,
        )
    )
    candidates.extend(
        _collect_candidates(
            source_dataset="kaggle_dmoneyballer",
            source_root=dmoneyballer_root,
            metadata_by_relpath=None,
            include_mixed=args.include_mixed,
        )
    )

    if not candidates:
        fail("No candidates found.")

    total_input_files = len(candidates)
    unique, duplicates = _dedup_by_sha256(candidates)

    print(f"Candidates: {total_input_files}")
    unique_sha256 = len(unique)
    print(f"Duplicates removed: {total_input_files - len(unique)}")

    cluster_ids, clusters = _dhash_clusters(unique, threshold=args.dhash_threshold)
    conflict_clusters, conflict_rows = _build_label_conflict_rows(unique, clusters)
    conflict_images = sum(len(clusters[cid]) for cid in conflict_clusters)

    label_conflict_policy: LabelConflictPolicy = args.label_conflict_policy

    if conflict_clusters and label_conflict_policy == "drop":
        keep = [c for idx, c in enumerate(unique) if cluster_ids[idx] not in conflict_clusters]
        unique = keep
        # Re-cluster after dropping to keep group-split behavior consistent with the remaining items.
        cluster_ids, clusters = _dhash_clusters(unique, threshold=args.dhash_threshold)

    cluster_to_split = _assign_splits_stratified_group(
        candidates=unique,
        cluster_ids=cluster_ids,
        clusters=clusters,
        ratios=ratios,
        seed=args.seed,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    if conflict_rows:
        _write_label_conflicts_csv(out_dir / "_LABEL_CONFLICTS.csv", conflict_rows)

    if conflict_clusters and label_conflict_policy == "fail":
        run_metadata = {
            "prepared_at": utc_now_iso(),
            "sources": [
                str(roboflow_root.relative_to(root) if roboflow_root.is_relative_to(root) else roboflow_root),
                str(kaggle_bristol_root.relative_to(root) if kaggle_bristol_root.is_relative_to(root) else kaggle_bristol_root),
                str(dmoneyballer_root.relative_to(root) if dmoneyballer_root.is_relative_to(root) else dmoneyballer_root),
            ],
            "output_path": str(out_dir.relative_to(root) if out_dir.is_relative_to(root) else out_dir),
            "mode": args.mode,
            "ratios": {"train": ratios[0], "valid": ratios[1], "test": ratios[2]},
            "seed": args.seed,
            "dhash_threshold": args.dhash_threshold,
            "include_mixed": bool(args.include_mixed),
            "total_input_files": total_input_files,
            "unique_images_sha256": unique_sha256,
            "unique_images": unique_sha256,
            "duplicates_removed": total_input_files - unique_sha256,
            "near_duplicate_clusters": len(clusters),
            "label_conflict_policy": label_conflict_policy,
            "label_conflict_clusters": len(conflict_clusters),
            "label_conflict_images": conflict_images,
            "dropped_label_conflict_images": 0,
            "aborted": True,
            "python": sys.version.replace("\n", " "),
            "platform": platform.platform(),
        }
        (out_dir / "_PREPARE_METADATA.json").write_text(
            json.dumps(run_metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        fail(
            f"Label-conflict clusters detected ({len(conflict_clusters)} clusters / {conflict_images} images). "
            f"See: {out_dir / '_LABEL_CONFLICTS.csv'} "
            f"(or rerun with --label-conflict-policy drop)."
        )

    for split in SPLITS:
        for label_int in range(1, 8):
            (out_dir / split / f"Type-{label_int}").mkdir(parents=True, exist_ok=True)
        if args.include_mixed:
            (out_dir / split / "Mixed").mkdir(parents=True, exist_ok=True)

    prepared_rows: list[dict[str, object]] = []
    summary: dict[str, Counter[str]] = {s: Counter() for s in SPLITS}
    split_totals = Counter()
    dropped_label_conflict_images = conflict_images if (conflict_clusters and label_conflict_policy == "drop") else 0

    mode: Literal["copy", "symlink", "hardlink"] = args.mode

    for idx, c in enumerate(unique):
        split = cluster_to_split[cluster_ids[idx]]
        if c.label_int is None:
            label_dir = "Mixed"
        else:
            label_dir = f"Type-{c.label_int}"

        filename = f"{c.sha256[:16]}{c.suffix or '.jpg'}"
        relpath = Path(split) / label_dir / filename
        dst = out_dir / relpath
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            fail(f"Collision: {dst}")
        link_or_copy_file(c.source_abspath, dst, mode=mode)

        prepared_rows.append(
            {
                "relpath": relpath.as_posix(),
                "label": label_dir,
                "split": split,
                "sha256": c.sha256,
                "dhash": c.dhash,
                "source_dataset": c.source_dataset,
                "source_relpath": c.source_relpath,
                "duplicate_count": len(duplicates[c.sha256]) if c.sha256 in duplicates else 1,
            }
        )

        summary[split][label_dir] += 1
        split_totals[split] += 1

    metadata_path = out_dir / "metadata.csv"
    with open(metadata_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "relpath",
                "label",
                "split",
                "sha256",
                "dhash",
                "source_dataset",
                "source_relpath",
                "duplicate_count",
            ],
        )
        writer.writeheader()
        writer.writerows(prepared_rows)

    (out_dir / "_DUPLICATES.json").write_text(json.dumps(duplicates, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    run_metadata = {
        "prepared_at": utc_now_iso(),
        "sources": [
            str(roboflow_root.relative_to(root) if roboflow_root.is_relative_to(root) else roboflow_root),
            str(kaggle_bristol_root.relative_to(root) if kaggle_bristol_root.is_relative_to(root) else kaggle_bristol_root),
            str(dmoneyballer_root.relative_to(root) if dmoneyballer_root.is_relative_to(root) else dmoneyballer_root),
        ],
        "output_path": str(out_dir.relative_to(root) if out_dir.is_relative_to(root) else out_dir),
        "mode": args.mode,
        "ratios": {"train": ratios[0], "valid": ratios[1], "test": ratios[2]},
        "seed": args.seed,
        "dhash_threshold": args.dhash_threshold,
        "include_mixed": bool(args.include_mixed),
        "total_input_files": total_input_files,
        "unique_images_sha256": unique_sha256,
        "unique_images": len(unique),
        "duplicates_removed": total_input_files - unique_sha256,
        "near_duplicate_clusters": len(clusters),
        "label_conflict_policy": label_conflict_policy,
        "label_conflict_clusters": len(conflict_clusters),
        "label_conflict_images": conflict_images,
        "dropped_label_conflict_images": dropped_label_conflict_images,
        "split_totals": dict(split_totals),
        "summary": {s: dict(summary[s]) for s in SPLITS},
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
    }
    (out_dir / "_PREPARE_METADATA.json").write_text(
        json.dumps(run_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Done.")
    print(f"Output: {out_dir.relative_to(root) if out_dir.is_relative_to(root) else out_dir}")
    print(f"Unique images: {len(unique)}")
    print(f"Label-conflict clusters: {len(conflict_clusters)}")
    if dropped_label_conflict_images:
        print(f"Dropped images (label-conflicts): {dropped_label_conflict_images}")
    for split in SPLITS:
        print(f"- {split}: {sum(summary[split].values())}")
    print(f"Metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
