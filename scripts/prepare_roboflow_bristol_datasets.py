from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import re
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_SOURCES = [
    Path("data/external/Bristol Stool.v2i.folder"),
    Path("data/external/Bristol-Stool-Boost.v1i.folder"),
    Path("data/external/Stool classification.v1i.folder"),
]

DEFAULT_OUT_DIR = Path("data/processed/bristol-roboflow-merged")
DEFAULT_METADATA_CSV = "metadata.csv"
DEFAULT_RUN_METADATA_JSON = "_PREPARE_METADATA.json"
DEFAULT_DUPLICATES_JSON = "_DUPLICATES.json"

SPLITS = ("train", "valid", "test")
SPLIT_PRIORITY = {"train": 0, "valid": 1, "test": 2}


@dataclass(frozen=True)
class SourceItem:
    dataset_name: str
    dataset_id: str
    split: str
    label_raw: str
    label: int | None
    source_relpath: str
    source_abspath: str
    sha256: str
    suffix: str


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def fail(message: str, exit_code: int = 1) -> "None":
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(exit_code)


def slugify(value: str) -> str:
    value = value.strip().lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    value = re.sub(r"-{2,}", "-", value).strip("-")
    return value or "dataset"


def safe_rmtree(path: Path) -> None:
    root = repo_root()
    data_root = root / "data"
    resolved = path.resolve()
    if data_root not in resolved.parents and resolved != data_root:
        fail(f"Refusing to delete non-data path: {resolved}")
    shutil.rmtree(resolved)


def link_or_copy_file(src: Path, dst: Path, mode: str) -> None:
    if mode == "copy":
        shutil.copy2(src, dst)
        return

    if mode == "hardlink":
        os.link(src, dst)
        return

    if mode == "symlink":
        relative_src = os.path.relpath(src, start=dst.parent)
        os.symlink(relative_src, dst)
        return

    fail(f"Unknown mode: {mode!r}")


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_label(label_dir_name: str) -> int | None:
    if label_dir_name.strip().lower() == "mixed":
        return None
    m = re.search(r"(?:type\s*[-_ ]?\s*)([1-7])\b", label_dir_name, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def canonical_label_dir(label: int | None) -> str:
    if label is None:
        return "Mixed"
    return f"Type-{label}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare (clean/merge) Roboflow Bristol folder datasets into a single ImageFolder-style dataset.",
    )
    parser.add_argument(
        "--sources",
        nargs="*",
        default=[str(p) for p in DEFAULT_SOURCES],
        help="Source dataset roots (default: built-in 3 Roboflow folders under data/external/)",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_OUT_DIR),
        help=f'Output directory relative to repo root (default: "{DEFAULT_OUT_DIR}")',
    )
    parser.add_argument(
        "--mode",
        choices=["copy", "symlink", "hardlink"],
        default="copy",
        help='How to place files into --out (default: "copy")',
    )
    parser.add_argument(
        "--split-mode",
        choices=["priority", "fail", "hash"],
        default="priority",
        help='How to resolve cross-dataset split conflicts (default: "priority")',
    )
    parser.add_argument(
        "--split-ratios",
        nargs=3,
        type=float,
        metavar=("TRAIN", "VALID", "TEST"),
        default=(0.8, 0.1, 0.1),
        help='Only for --split-mode=hash. Ratios for train/valid/test (default: 0.8 0.1 0.1)',
    )
    parser.add_argument(
        "--include-mixed",
        action="store_true",
        help="Include Mixed class (default: excluded)",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete existing --out directory before writing outputs",
    )
    return parser.parse_args()


def split_from_hash(sha256_hex: str, ratios: tuple[float, float, float]) -> str:
    train_r, valid_r, test_r = ratios
    if train_r <= 0 or valid_r < 0 or test_r < 0:
        fail("--split-ratios must be non-negative and train must be > 0")
    s = train_r + valid_r + test_r
    if abs(s - 1.0) > 1e-6:
        fail(f"--split-ratios must sum to 1.0 (got {s})")

    # Deterministic: use first 8 hex chars as a 32-bit integer.
    bucket = int(sha256_hex[:8], 16) / 0xFFFFFFFF
    if bucket < train_r:
        return "train"
    if bucket < train_r + valid_r:
        return "valid"
    return "test"


def collect_source_items(source_root: Path) -> list[SourceItem]:
    root = repo_root()
    if not source_root.is_absolute():
        source_root = (root / source_root).resolve()
    if not source_root.exists():
        fail(f"Source does not exist: {source_root}")
    if not source_root.is_dir():
        fail(f"Source is not a directory: {source_root}")

    dataset_name = source_root.name
    dataset_id = slugify(dataset_name)

    items: list[SourceItem] = []
    for split in SPLITS:
        split_dir = source_root / split
        if not split_dir.exists():
            continue
        for label_dir in sorted([p for p in split_dir.iterdir() if p.is_dir()]):
            label_raw = label_dir.name
            label = parse_label(label_raw)
            if label is None and label_raw.strip().lower() != "mixed":
                fail(f"Unrecognized label folder name: {label_raw} (in {label_dir})")

            for file_path in label_dir.rglob("*"):
                if not file_path.is_file():
                    continue

                sha256_hex = compute_sha256(file_path)
                rel = file_path.relative_to(source_root)
                items.append(
                    SourceItem(
                        dataset_name=dataset_name,
                        dataset_id=dataset_id,
                        split=split,
                        label_raw=label_raw,
                        label=label,
                        source_relpath=str(rel),
                        source_abspath=str(file_path.resolve()),
                        sha256=sha256_hex,
                        suffix=file_path.suffix.lower(),
                    )
                )

    if not items:
        fail(f"No files found under expected split dirs in: {source_root}")

    return items


def main() -> int:
    args = parse_args()

    root = repo_root()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir = out_dir.resolve()

    if out_dir.exists():
        if not args.force:
            fail(f"Output directory already exists: {out_dir} (use --force to overwrite)")
        safe_rmtree(out_dir)

    sources = [Path(s) for s in args.sources]
    if not sources:
        fail("--sources must contain at least one path")

    print("Collecting source items...")
    all_items: list[SourceItem] = []
    for src in sources:
        items = collect_source_items(src)
        all_items.extend(items)

    if not args.include_mixed:
        all_items = [s for s in all_items if s.label is not None]

    if not all_items:
        fail("No items to process (after applying filters)")

    # Group by sha256 and validate label consistency.
    sha_to_items: dict[str, list[SourceItem]] = {}
    for item in all_items:
        sha_to_items.setdefault(item.sha256, []).append(item)

    duplicates: dict[str, list[dict[str, str]]] = {}
    prepared: list[dict[str, object]] = []

    # Deterministic representative selection
    def sort_key(it: SourceItem) -> tuple[str, str, str]:
        return (it.dataset_id, it.split, it.source_relpath)

    print(f"Unique images (sha256): {len(sha_to_items)} (from {len(all_items)} files)")

    out_dir.mkdir(parents=True, exist_ok=True)

    # Materialize outputs
    for sha256_hex, items in sorted(sha_to_items.items(), key=lambda kv: kv[0]):
        items_sorted = sorted(items, key=sort_key)

        labels = {it.label for it in items_sorted}
        if len(labels) != 1:
            fail(
                f"Label conflict for sha256={sha256_hex[:12]}: {sorted(labels)}\\n"
                + "\\n".join([f"- {it.dataset_name}/{it.source_relpath} ({it.split}/{it.label_raw})" for it in items_sorted])
            )
        (label,) = labels

        source_splits = {it.split for it in items_sorted}
        if args.split_mode == "fail" and len(source_splits) > 1:
            fail(
                f"Split conflict for sha256={sha256_hex[:12]} across {sorted(source_splits)}\\n"
                + "\\n".join([f"- {it.dataset_name}/{it.source_relpath} ({it.split}/{it.label_raw})" for it in items_sorted])
            )
        if args.split_mode == "hash":
            assigned_split = split_from_hash(sha256_hex, tuple(args.split_ratios))
        elif args.split_mode == "priority":
            assigned_split = max(source_splits, key=lambda sp: SPLIT_PRIORITY.get(sp, -1))
        else:
            # fail mode with no conflict
            assigned_split = next(iter(source_splits))

        label_dir = canonical_label_dir(label)
        representative = items_sorted[0]
        suffix = representative.suffix or ".jpg"
        filename = f"{sha256_hex[:16]}{suffix}"

        relpath = Path(assigned_split) / label_dir / filename
        dst_path = out_dir / relpath
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        link_or_copy_file(Path(representative.source_abspath), dst_path, mode=args.mode)

        prepared.append(
            {
                "relpath": str(relpath),
                "label": label_dir,
                "split": assigned_split,
                "sha256": sha256_hex,
                "source_dataset": representative.dataset_name,
                "source_relpath": representative.source_relpath,
                "duplicate_count": len(items_sorted),
            }
        )

        if len(items_sorted) > 1:
            duplicates[sha256_hex] = [
                {
                    "dataset": it.dataset_name,
                    "split": it.split,
                    "label_raw": it.label_raw,
                    "source_relpath": it.source_relpath,
                }
                for it in items_sorted
            ]

    # Write metadata.csv
    metadata_path = out_dir / DEFAULT_METADATA_CSV
    with open(metadata_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "relpath",
                "label",
                "split",
                "sha256",
                "source_dataset",
                "source_relpath",
                "duplicate_count",
            ],
        )
        writer.writeheader()
        writer.writerows(prepared)

    # Write duplicates details
    (out_dir / DEFAULT_DUPLICATES_JSON).write_text(
        json.dumps(duplicates, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # Summary counts
    summary = {split: {} for split in SPLITS}
    for row in prepared:
        split = str(row["split"])
        label = str(row["label"])
        summary[split][label] = summary[split].get(label, 0) + 1

    run_metadata = {
        "prepared_at": datetime.now(timezone.utc).isoformat(),
        "sources": [str(p) for p in sources],
        "output_path": str(out_dir),
        "mode": args.mode,
        "split_mode": args.split_mode,
        "split_ratios": list(args.split_ratios),
        "include_mixed": bool(args.include_mixed),
        "total_input_files": len(all_items),
        "unique_images": len(prepared),
        "duplicates_removed": len(all_items) - len(prepared),
        "summary": summary,
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
    }
    (out_dir / DEFAULT_RUN_METADATA_JSON).write_text(
        json.dumps(run_metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Done.")
    print(f"Output: {out_dir}")
    print(f"Unique images: {len(prepared)}")
    print(f"Duplicates removed: {len(all_items) - len(prepared)}")
    for split in SPLITS:
        total = sum(summary[split].values())
        print(f"- {split}: {total}")
    print(f"Metadata: {metadata_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

