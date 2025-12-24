from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Allow running from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.datasets.dataset_tools import (  # noqa: E402
    build_manifest_rows,
    fail,
    utc_now_iso,
    write_manifest,
)


DEFAULT_ROOT = Path("data/processed/bristol-roboflow-merged")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build dataset manifest (sha256 + dhash + image metadata).")
    parser.add_argument(
        "--root",
        default=str(DEFAULT_ROOT),
        help=f'Dataset root directory (default: "{DEFAULT_ROOT}")',
    )
    parser.add_argument(
        "--out",
        default="manifest.parquet",
        help='Output path (.csv/.jsonl/.parquet). If relative, it is relative to --root. (default: "manifest.parquet")',
    )
    parser.add_argument(
        "--hash-size",
        type=int,
        default=8,
        help="dHash size (default: 8 => 64-bit).",
    )
    parser.add_argument(
        "--no-sha256",
        action="store_true",
        help="Skip sha256 computation (useful if you only want dhash/image metadata).",
    )
    parser.add_argument(
        "--no-reuse-sha256-from-metadata",
        action="store_true",
        help="Ignore sha256 from metadata.csv and recompute from file bytes.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    dataset_root = Path(args.root)
    if not dataset_root.is_absolute():
        dataset_root = (REPO_ROOT / dataset_root).resolve()

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (dataset_root / out_path).resolve()

    rows = build_manifest_rows(
        dataset_root,
        hash_size=args.hash_size,
        compute_sha=not args.no_sha256,
        reuse_sha_from_metadata=not args.no_reuse_sha256_from_metadata,
    )
    if not rows:
        fail(f"No image files found under: {dataset_root}")

    write_manifest(rows, out_path)

    num_errors = sum(1 for r in rows if r.error)
    print("Done.")
    print(f"- created_at: {utc_now_iso()}")
    print(f"- images: {len(rows)}")
    print(f"- errors: {num_errors}")
    print(f"- out: {out_path.relative_to(dataset_root) if out_path.is_relative_to(dataset_root) else out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
