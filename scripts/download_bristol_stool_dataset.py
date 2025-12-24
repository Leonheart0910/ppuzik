from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_DATASET_SLUG = "tomerzilbershtein/bristol-stool-categorized-photos"
DEFAULT_OUT_DIR = Path("data/external/bristol-stool-categorized-photos")
DEFAULT_METADATA_FILENAME = "_DOWNLOAD_METADATA.json"


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def fail(message: str, exit_code: int = 1) -> "None":
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(exit_code)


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


def materialize_tree(src_dir: Path, dst_dir: Path, mode: str) -> int:
    file_count = 0
    for src_path in src_dir.rglob("*"):
        rel_path = src_path.relative_to(src_dir)
        dst_path = dst_dir / rel_path
        if src_path.is_dir():
            dst_path.mkdir(parents=True, exist_ok=True)
            continue

        dst_path.parent.mkdir(parents=True, exist_ok=True)
        link_or_copy_file(src_path, dst_path, mode=mode)
        file_count += 1

    return file_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Bristol Stool image dataset from Kaggle via kagglehub.",
    )
    parser.add_argument(
        "--dataset",
        default=DEFAULT_DATASET_SLUG,
        help=f'Kaggle dataset slug (default: "{DEFAULT_DATASET_SLUG}")',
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
        "--force",
        action="store_true",
        help="Delete existing --out directory before downloading",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    try:
        import kagglehub  # type: ignore
    except ModuleNotFoundError:
        fail('Missing dependency "kagglehub". Install with: python -m pip install kagglehub')

    root = repo_root()
    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = root / out_dir
    out_dir = out_dir.resolve()

    if out_dir.exists():
        if not args.force:
            fail(f"Output directory already exists: {out_dir} (use --force to overwrite)")
        safe_rmtree(out_dir)

    print(f"Downloading dataset: {args.dataset}")
    cache_path = Path(kagglehub.dataset_download(args.dataset)).resolve()
    if not cache_path.exists():
        fail(f"kagglehub returned a non-existent path: {cache_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    file_count = materialize_tree(cache_path, out_dir, mode=args.mode)

    metadata = {
        "dataset": args.dataset,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "kagglehub_cache_path": str(cache_path),
        "output_path": str(out_dir),
        "mode": args.mode,
        "files_copied": file_count,
        "python": sys.version.replace("\n", " "),
        "platform": platform.platform(),
    }
    (out_dir / DEFAULT_METADATA_FILENAME).write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print("Done.")
    print(f"Output: {out_dir}")
    print(f"Files: {file_count}")
    print(f"Cache: {cache_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

