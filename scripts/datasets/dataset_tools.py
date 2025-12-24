from __future__ import annotations

import csv
import hashlib
import json
import os
import shutil
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Literal

from PIL import Image, ImageOps

SPLITS: tuple[str, ...] = ("train", "valid", "test")
IMAGE_SUFFIXES: set[str] = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}


def fail(message: str, exit_code: int = 1) -> "None":
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(exit_code)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_rmtree(path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    data_root = root / "data"
    resolved = path.resolve()
    if data_root not in resolved.parents and resolved != data_root:
        fail(f"Refusing to delete non-data path: {resolved}")
    shutil.rmtree(resolved)


def link_or_copy_file(src: Path, dst: Path, mode: Literal["copy", "symlink", "hardlink"]) -> None:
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


def parse_label_int(label_str: str | None) -> int | None:
    if not label_str:
        return None
    s = label_str.strip().lower()
    if s == "mixed":
        return None
    # Accept "Type-1", "Type 1", "type1", etc.
    for digit in range(1, 8):
        if f"type{digit}" in s or f"type-{digit}" in s or f"type {digit}" in s:
            return digit
    return None


def infer_split_label_from_relpath(relpath: str) -> tuple[str | None, str | None]:
    parts = Path(relpath).parts
    split = parts[0] if parts and parts[0] in SPLITS else None

    label = None
    if split and len(parts) >= 2:
        label = parts[1]
    else:
        # Heuristic: find a component that looks like a label dir.
        for part in parts:
            if parse_label_int(part) is not None or part.strip().lower() == "mixed":
                label = part
                break
    return split, label


def open_image_for_hashing(path: Path) -> Image.Image:
    im = Image.open(path)
    im = ImageOps.exif_transpose(im)
    if im.mode != "RGB":
        im = im.convert("RGB")
    return im


def compute_dhash_hex(im: Image.Image, hash_size: int = 8) -> str:
    if hash_size <= 0:
        raise ValueError("hash_size must be > 0")

    # dHash: difference between adjacent pixels (horizontal).
    gray = im.convert("L")
    resized = gray.resize((hash_size + 1, hash_size), Image.Resampling.LANCZOS)
    pixels = list(resized.getdata())
    width = hash_size + 1

    bits = 0
    for row in range(hash_size):
        row_offset = row * width
        for col in range(hash_size):
            left = pixels[row_offset + col]
            right = pixels[row_offset + col + 1]
            bits = (bits << 1) | (1 if left > right else 0)

    hex_len = (hash_size * hash_size + 3) // 4
    return f"{bits:0{hex_len}x}"


def hamming_distance_hex(a: str, b: str) -> int:
    return (int(a, 16) ^ int(b, 16)).bit_count()


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        parent = self.parent
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra = self.find(a)
        rb = self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


@dataclass(frozen=True)
class ManifestRow:
    relpath: str
    split: str | None
    label: str | None
    label_int: int | None
    sha256: str | None
    dhash: str | None
    width: int | None
    height: int | None
    format: str | None
    mode: str | None
    has_exif: bool | None
    source_dataset: str | None
    source_relpath: str | None
    error: str | None


MANIFEST_COLUMNS: tuple[str, ...] = (
    "relpath",
    "split",
    "label",
    "label_int",
    "sha256",
    "dhash",
    "width",
    "height",
    "format",
    "mode",
    "has_exif",
    "source_dataset",
    "source_relpath",
    "error",
)


def load_metadata_csv(dataset_root: Path) -> dict[str, dict[str, str]]:
    metadata_path = dataset_root / "metadata.csv"
    if not metadata_path.exists():
        return {}

    rows: dict[str, dict[str, str]] = {}
    with open(metadata_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            relpath = (row.get("relpath") or "").strip()
            if not relpath:
                continue
            rows[relpath] = {k: (v or "") for k, v in row.items()}
    return rows


def iter_image_files(dataset_root: Path) -> Iterable[Path]:
    for path in dataset_root.rglob("*"):
        if not path.is_file():
            continue
        # Skip common non-image artifacts.
        if path.name.startswith("."):
            continue
        if path.name.endswith((".csv", ".json", ".jsonl", ".parquet", ".md")):
            continue
        suffix = path.suffix.lower()
        if suffix in IMAGE_SUFFIXES or suffix == "":
            yield path


def build_manifest_rows(
    dataset_root: Path,
    *,
    hash_size: int = 8,
    compute_sha: bool = True,
    reuse_sha_from_metadata: bool = True,
) -> list[ManifestRow]:
    dataset_root = dataset_root.resolve()
    if not dataset_root.exists():
        fail(f"Dataset root does not exist: {dataset_root}")
    if not dataset_root.is_dir():
        fail(f"Dataset root is not a directory: {dataset_root}")

    metadata_by_relpath = load_metadata_csv(dataset_root)

    rows: list[ManifestRow] = []
    for file_path in sorted(iter_image_files(dataset_root)):
        relpath = file_path.relative_to(dataset_root).as_posix()

        meta = metadata_by_relpath.get(relpath, {})
        split = (meta.get("split") or "").strip() or None
        label = (meta.get("label") or "").strip() or None
        sha256 = (meta.get("sha256") or "").strip() or None
        source_dataset = (meta.get("source_dataset") or "").strip() or None
        source_relpath = (meta.get("source_relpath") or "").strip() or None

        inferred_split, inferred_label = infer_split_label_from_relpath(relpath)
        split = split or inferred_split
        label = label or inferred_label
        label_int = parse_label_int(label)

        dhash_hex: str | None = None
        width = height = None
        fmt = mode = None
        has_exif: bool | None = None
        error: str | None = None

        try:
            with Image.open(file_path) as opened:
                fmt = opened.format
                mode = opened.mode
                exif = opened.getexif()
                has_exif = bool(exif) and len(exif) > 0

            im = open_image_for_hashing(file_path)
            width, height = im.size
            dhash_hex = compute_dhash_hex(im, hash_size=hash_size)
        except Exception as e:  # noqa: BLE001
            error = f"{type(e).__name__}: {e}"

        if compute_sha and (not sha256 or not reuse_sha_from_metadata):
            try:
                sha256 = compute_sha256(file_path)
            except Exception as e:  # noqa: BLE001
                error = error or f"{type(e).__name__}: {e}"

        rows.append(
            ManifestRow(
                relpath=relpath,
                split=split,
                label=label,
                label_int=label_int,
                sha256=sha256,
                dhash=dhash_hex,
                width=width,
                height=height,
                format=fmt,
                mode=mode,
                has_exif=has_exif,
                source_dataset=source_dataset,
                source_relpath=source_relpath,
                error=error,
            )
        )
    return rows


def _rows_to_dicts(rows: Iterable[ManifestRow]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for r in rows:
        out.append(
            {
                "relpath": r.relpath,
                "split": r.split,
                "label": r.label,
                "label_int": r.label_int,
                "sha256": r.sha256,
                "dhash": r.dhash,
                "width": r.width,
                "height": r.height,
                "format": r.format,
                "mode": r.mode,
                "has_exif": r.has_exif,
                "source_dataset": r.source_dataset,
                "source_relpath": r.source_relpath,
                "error": r.error,
            }
        )
    return out


def write_manifest(rows: list[ManifestRow], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    dict_rows = _rows_to_dicts(rows)

    if suffix == ".csv":
        with open(out_path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(MANIFEST_COLUMNS))
            writer.writeheader()
            writer.writerows(dict_rows)
        return

    if suffix == ".jsonl":
        with open(out_path, "w", encoding="utf-8") as f:
            for row in dict_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return

    if suffix == ".parquet":
        try:
            import pandas as pd  # type: ignore
        except ModuleNotFoundError:
            fail('Missing dependency "pandas". Install with: python -m pip install pandas pyarrow')
        df = pd.DataFrame(dict_rows, columns=list(MANIFEST_COLUMNS))
        df.to_parquet(out_path, index=False)
        return

    fail(f"Unsupported manifest output format: {out_path} (use .csv/.jsonl/.parquet)")


def read_manifest(path: Path) -> list[ManifestRow]:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        rows: list[ManifestRow] = []
        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                rows.append(
                    ManifestRow(
                        relpath=(r.get("relpath") or "").strip(),
                        split=(r.get("split") or "").strip() or None,
                        label=(r.get("label") or "").strip() or None,
                        label_int=int(r["label_int"]) if (r.get("label_int") or "").strip() else None,
                        sha256=(r.get("sha256") or "").strip() or None,
                        dhash=(r.get("dhash") or "").strip() or None,
                        width=int(r["width"]) if (r.get("width") or "").strip() else None,
                        height=int(r["height"]) if (r.get("height") or "").strip() else None,
                        format=(r.get("format") or "").strip() or None,
                        mode=(r.get("mode") or "").strip() or None,
                        has_exif=_parse_bool_or_none(r.get("has_exif")),
                        source_dataset=(r.get("source_dataset") or "").strip() or None,
                        source_relpath=(r.get("source_relpath") or "").strip() or None,
                        error=(r.get("error") or "").strip() or None,
                    )
                )
        return rows

    if suffix == ".jsonl":
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                rows.append(
                    ManifestRow(
                        relpath=str(r.get("relpath") or ""),
                        split=_none_if_empty(r.get("split")),
                        label=_none_if_empty(r.get("label")),
                        label_int=r.get("label_int"),
                        sha256=_none_if_empty(r.get("sha256")),
                        dhash=_none_if_empty(r.get("dhash")),
                        width=r.get("width"),
                        height=r.get("height"),
                        format=_none_if_empty(r.get("format")),
                        mode=_none_if_empty(r.get("mode")),
                        has_exif=r.get("has_exif"),
                        source_dataset=_none_if_empty(r.get("source_dataset")),
                        source_relpath=_none_if_empty(r.get("source_relpath")),
                        error=_none_if_empty(r.get("error")),
                    )
                )
        return rows

    if suffix == ".parquet":
        try:
            import pandas as pd  # type: ignore
        except ModuleNotFoundError:
            fail('Missing dependency "pandas". Install with: python -m pip install pandas pyarrow')
        df = pd.read_parquet(path)
        rows = []
        for r in df.to_dict(orient="records"):
            rows.append(
                ManifestRow(
                    relpath=str(r.get("relpath") or ""),
                    split=_none_if_empty(r.get("split")),
                    label=_none_if_empty(r.get("label")),
                    label_int=_to_int_or_none(r.get("label_int")),
                    sha256=_none_if_empty(r.get("sha256")),
                    dhash=_none_if_empty(r.get("dhash")),
                    width=_to_int_or_none(r.get("width")),
                    height=_to_int_or_none(r.get("height")),
                    format=_none_if_empty(r.get("format")),
                    mode=_none_if_empty(r.get("mode")),
                    has_exif=_to_bool_or_none(r.get("has_exif")),
                    source_dataset=_none_if_empty(r.get("source_dataset")),
                    source_relpath=_none_if_empty(r.get("source_relpath")),
                    error=_none_if_empty(r.get("error")),
                )
            )
        return rows

    fail(f"Unsupported manifest format: {path} (use .csv/.jsonl/.parquet)")


def _none_if_empty(value: Any) -> str | None:
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def _parse_bool_or_none(value: Any) -> bool | None:
    if value is None:
        return None
    s = str(value).strip().lower()
    if s in {"true", "1", "yes"}:
        return True
    if s in {"false", "0", "no"}:
        return False
    return None


def _to_int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    s = str(value).strip()
    if not s:
        return None
    return int(float(s))


def _to_bool_or_none(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    return _parse_bool_or_none(value)


def dhash_clusters(
    rows: list[ManifestRow],
    *,
    threshold: int,
    union_by_sha256: bool = True,
) -> tuple[list[int], dict[int, list[int]]]:
    if threshold < 0:
        raise ValueError("threshold must be >= 0")

    n = len(rows)
    uf = UnionFind(n)

    if union_by_sha256:
        sha_to_idx: dict[str, int] = {}
        for idx, row in enumerate(rows):
            if not row.sha256:
                continue
            other = sha_to_idx.get(row.sha256)
            if other is None:
                sha_to_idx[row.sha256] = idx
                continue
            uf.union(idx, other)

    dhash_ints: list[int | None] = []
    for row in rows:
        if row.dhash:
            dhash_ints.append(int(row.dhash, 16))
        else:
            dhash_ints.append(None)

    idxs = [i for i, v in enumerate(dhash_ints) if v is not None]
    # Naive pairwise (OK for hundreds~few thousands). Guard for very large n.
    if len(idxs) > 8000:
        fail(
            f"Too many items for naive dhash clustering ({len(idxs)}). "
            "Reduce dataset or implement embedding-based dedup first."
        )

    for i_pos, i in enumerate(idxs):
        vi = dhash_ints[i]
        assert vi is not None
        for j in idxs[i_pos + 1 :]:
            vj = dhash_ints[j]
            assert vj is not None
            if (vi ^ vj).bit_count() <= threshold:
                uf.union(i, j)

    root_to_cluster: dict[int, int] = {}
    cluster_ids: list[int] = []
    clusters: dict[int, list[int]] = {}
    next_cluster = 0

    for i in range(n):
        root = uf.find(i)
        cluster = root_to_cluster.get(root)
        if cluster is None:
            cluster = next_cluster
            root_to_cluster[root] = cluster
            clusters[cluster] = []
            next_cluster += 1
        cluster_ids.append(cluster)
        clusters[cluster].append(i)

    return cluster_ids, clusters
