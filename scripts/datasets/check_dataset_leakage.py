from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

# Allow running from any working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.datasets.dataset_tools import (  # noqa: E402
    MANIFEST_COLUMNS,
    SPLITS,
    build_manifest_rows,
    dhash_clusters,
    fail,
    read_manifest,
    utc_now_iso,
)


DEFAULT_ROOT = Path("data/processed/bristol-roboflow-merged")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Check split leakage (sha256 + dhash clusters) and write a leakage report.",
    )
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
        "--out",
        default="leakage_report.json",
        help='Output report path. If relative, it is relative to --root. (default: "leakage_report.json")',
    )
    parser.add_argument(
        "--dhash-threshold",
        type=int,
        default=6,
        help="Hamming distance threshold for near-duplicate clustering (default: 6).",
    )
    parser.add_argument(
        "--emit-csv",
        action="store_true",
        help="Also write leak_sha256.csv and leak_dhash_clusters.csv next to --out.",
    )
    parser.add_argument(
        "--allow-errors",
        action="store_true",
        help="Do not fail when manifest contains image load/hash errors.",
    )
    parser.add_argument(
        "--no-fail",
        action="store_true",
        help="Always exit 0 (still writes report).",
    )
    return parser.parse_args()


def _norm_split(split: str | None) -> str:
    s = (split or "").strip()
    return s if s in SPLITS else (s or "unsplit")


def _fmt_path(path: Path | None) -> str | None:
    if path is None:
        return None
    if path.is_relative_to(REPO_ROOT):
        return str(path.relative_to(REPO_ROOT))
    return str(path)


def write_leak_csv(path: Path, rows: list[dict[str, object]], columns: list[str]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    args = parse_args()

    dataset_root = Path(args.root)
    if not dataset_root.is_absolute():
        dataset_root = (REPO_ROOT / dataset_root).resolve()

    out_path = Path(args.out)
    if not out_path.is_absolute():
        out_path = (dataset_root / out_path).resolve()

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

    num_errors = sum(1 for r in rows if r.error)

    # sha256 leakage: same sha across multiple splits
    sha_to_splits: dict[str, set[str]] = {}
    sha_to_rows: dict[str, list[int]] = {}
    for idx, r in enumerate(rows):
        if not r.sha256:
            continue
        sha_to_splits.setdefault(r.sha256, set()).add(_norm_split(r.split))
        sha_to_rows.setdefault(r.sha256, []).append(idx)

    sha_leak_keys = [sha for sha, splits in sha_to_splits.items() if len(splits) > 1]
    sha_leak_count = len(sha_leak_keys)

    cluster_ids, clusters = dhash_clusters(rows, threshold=args.dhash_threshold, union_by_sha256=True)

    cross_split_clusters: list[int] = []
    label_conflict_clusters: list[int] = []

    for cluster_id, idxs in clusters.items():
        splits = {_norm_split(rows[i].split) for i in idxs}
        labels = {rows[i].label_int if rows[i].label_int is not None else rows[i].label for i in idxs}
        if len(splits) > 1:
            cross_split_clusters.append(cluster_id)
        if len(labels) > 1:
            label_conflict_clusters.append(cluster_id)

    report = {
        "created_at": utc_now_iso(),
        "dataset_root": _fmt_path(dataset_root),
        "manifest_path": _fmt_path(manifest_path),
        "manifest_columns": list(MANIFEST_COLUMNS),
        "manifest_rows": len(rows),
        "manifest_error_rows": num_errors,
        "sha256": {
            "unique_sha256": len(sha_to_splits),
            "cross_split_sha256_count": sha_leak_count,
        },
        "dhash": {
            "threshold": args.dhash_threshold,
            "num_clusters": len(clusters),
            "cross_split_clusters": len(cross_split_clusters),
            "label_conflict_clusters": len(label_conflict_clusters),
        },
        "fail": False,
        "fail_reasons": [],
    }

    fail_reasons: list[str] = []
    if sha_leak_count > 0:
        fail_reasons.append("sha256_cross_split_duplicates")
    if len(cross_split_clusters) > 0:
        fail_reasons.append("dhash_cross_split_clusters")
    if len(label_conflict_clusters) > 0:
        fail_reasons.append("dhash_label_conflict_clusters")
    if num_errors > 0 and not args.allow_errors:
        fail_reasons.append("manifest_has_errors")

    report["fail"] = bool(fail_reasons)
    report["fail_reasons"] = fail_reasons

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if args.emit_csv:
        out_dir = out_path.parent

        sha_rows: list[dict[str, object]] = []
        for sha in sorted(sha_leak_keys):
            idxs = sha_to_rows[sha]
            splits = sorted({_norm_split(rows[i].split) for i in idxs})
            for i in idxs:
                sha_rows.append(
                    {
                        "sha256": sha,
                        "num_splits": len(splits),
                        "splits": ",".join(splits),
                        "split": _norm_split(rows[i].split),
                        "label": rows[i].label,
                        "relpath": rows[i].relpath,
                    }
                )
        write_leak_csv(
            out_dir / "leak_sha256.csv",
            sha_rows,
            ["sha256", "num_splits", "splits", "split", "label", "relpath"],
        )

        cluster_rows: list[dict[str, object]] = []
        flagged = set(cross_split_clusters) | set(label_conflict_clusters)
        for cluster_id in sorted(flagged):
            idxs = clusters[cluster_id]
            splits = sorted({_norm_split(rows[i].split) for i in idxs})
            labels = sorted({rows[i].label_int if rows[i].label_int is not None else rows[i].label for i in idxs})
            for i in idxs:
                cluster_rows.append(
                    {
                        "cluster_id": cluster_id,
                        "size": len(idxs),
                        "splits": ",".join(splits),
                        "labels": ",".join(str(x) for x in labels),
                        "split": _norm_split(rows[i].split),
                        "label": rows[i].label,
                        "relpath": rows[i].relpath,
                        "sha256": rows[i].sha256,
                        "dhash": rows[i].dhash,
                    }
                )
        write_leak_csv(
            out_dir / "leak_dhash_clusters.csv",
            cluster_rows,
            ["cluster_id", "size", "splits", "labels", "split", "label", "relpath", "sha256", "dhash"],
        )

    print("Done.")
    print(f"- created_at: {report['created_at']}")
    print(f"- rows: {report['manifest_rows']}")
    print(f"- manifest_errors: {report['manifest_error_rows']}")
    print(f"- sha256_cross_split: {report['sha256']['cross_split_sha256_count']}")
    print(f"- dhash_cross_split_clusters: {report['dhash']['cross_split_clusters']}")
    print(f"- dhash_label_conflict_clusters: {report['dhash']['label_conflict_clusters']}")
    print(f"- report: {out_path.relative_to(dataset_root) if out_path.is_relative_to(dataset_root) else out_path}")

    if args.no_fail:
        return 0
    return 1 if report["fail"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
