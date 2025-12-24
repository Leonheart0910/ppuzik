from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_OWNER = "dmoneyballer"
DEFAULT_TYPES = [1, 2, 3, 4, 5, 6]
DEFAULT_OUT_ROOT = Path("data/external/dmoneyballer")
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


def dataset_slug(owner: str, type_number: int) -> str:
    return f"{owner}/type{type_number}"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Kaggle datasets dmoneyballer/type1~6 via kagglehub.",
    )
    parser.add_argument(
        "--types",
        nargs="*",
        type=int,
        default=DEFAULT_TYPES,
        help="Type numbers to download (default: 1 2 3 4 5 6)",
    )
    parser.add_argument(
        "--out-root",
        default=str(DEFAULT_OUT_ROOT),
        help=f'Output root relative to repo root (default: "{DEFAULT_OUT_ROOT}")',
    )
    parser.add_argument(
        "--mode",
        choices=["copy", "symlink", "hardlink"],
        default="copy",
        help='How to place files into --out-root (default: "copy")',
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Delete existing output directories before downloading",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    types = sorted(set(args.types))
    if not types:
        fail("--types must contain at least one type number")
    for t in types:
        if t < 1:
            fail(f"Invalid type number: {t} (must be >= 1)")

    try:
        import kagglehub  # type: ignore
    except ModuleNotFoundError:
        fail('Missing dependency "kagglehub". Install with: python -m pip install kagglehub')

    root = repo_root()
    out_root = Path(args.out_root)
    if not out_root.is_absolute():
        out_root = root / out_root
    out_root = out_root.resolve()

    results: list[dict[str, object]] = []

    for t in types:
        slug = dataset_slug(DEFAULT_OWNER, t)
        out_dir = (out_root / f"type{t}").resolve()

        if out_dir.exists():
            if not args.force:
                fail(f"Output directory already exists: {out_dir} (use --force to overwrite)")
            safe_rmtree(out_dir)

        print(f"Downloading dataset: {slug}")
        cache_path = Path(kagglehub.dataset_download(slug)).resolve()
        if not cache_path.exists():
            fail(f"kagglehub returned a non-existent path: {cache_path}")

        out_dir.mkdir(parents=True, exist_ok=True)
        file_count = materialize_tree(cache_path, out_dir, mode=args.mode)

        metadata = {
            "owner": DEFAULT_OWNER,
            "type": t,
            "dataset": slug,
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

        results.append(
            {
                "type": t,
                "dataset": slug,
                "output": str(out_dir),
                "files": file_count,
                "cache": str(cache_path),
            }
        )

    print("Done.")
    for r in results:
        print(f'- type{r["type"]}: {r["files"]} files -> {r["output"]}')

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

