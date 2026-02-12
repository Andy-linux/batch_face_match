"""
Convert model_name <-> post_id parquet mapping into pairs.csv.

Main use case:
- Source mapping table in parquet with columns like: model_name, post_id
- Reference images under: <ref_root>/<model_name>/*
- Post images under: <post_root>/<post_id>/*

Output:
- pairs CSV (person_id, post_id) for batch_face_match.py --pairs-csv
- optional ref/post image manifest parquet files for path-indexed runs

By default, the script validates folder existence/image availability, and writes
deduplicated pairs via an on-disk SQLite key table (memory friendly).

You can also switch to direct export mode (no folder validation + no dedupe)
to dump all mapping rows quickly.
"""

from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import pyarrow as pa
import pyarrow.parquet as pq


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# -----------------------------------------------------------------------------
# Config Zone
# -----------------------------------------------------------------------------

CONFIG = {
    "inputs": {
        # Source parquet mapping table (required)
        "links_parquet": "/mnt/xianbeipstars/insightface/pornstars_post_links.parquet",
        # Optional for folder validation / manifest build
        "ref_root": "/mnt/xianbeipstars/insightface/input/ref",
        "post_root": "/mnt/xianbeipstars/insightface/input/test_post",
    },
    "outputs": {
        # Required
        "pairs_csv": "/mnt/xianbeipstars/insightface/input/pairs_test.csv",
        # Optional report
        "report_json": "/mnt/xianbeipstars/insightface/output/extract_report_test.json",
        # Optional manifests for batch_face_match.py manifest mode
        "ref_manifest_parquet": "/mnt/xianbeipstars/insightface/input/ref_images_manifest.parquet",
        "post_manifest_parquet": "/mnt/xianbeipstars/insightface/input/test_post_images_manifest.parquet",
    },
    "columns": {
        "model_column": "model_name",
        "post_column": "post_id",
    },
    "pipeline": {
        "manifest_scope": "pair-targeted",  # pair-targeted | all-folders
        "batch_size": 200_000,
        "log_every_rows": 1_000_000,
        "include_empty_folders": False,
        "validate_folders": True,
        "dedupe_pairs": True,
        "recursive_scan": True,
        "encoding": "utf-8",
    },
}


@dataclass
class FolderScan:
    folder_count: int
    folders_with_images: int
    image_count: int
    image_count_by_folder: Dict[str, int]


@dataclass
class ExtractStats:
    total_rows: int = 0
    null_rows: int = 0
    missing_ref_folder_rows: int = 0
    missing_ref_images_rows: int = 0
    missing_post_folder_rows: int = 0
    missing_post_images_rows: int = 0
    valid_rows: int = 0
    unique_pairs: int = 0
    duplicate_pairs_dropped: int = 0
    output_rows: int = 0


@dataclass
class ManifestStats:
    folder_candidates: int = 0
    folders_scanned: int = 0
    missing_folders: int = 0
    image_rows: int = 0


def parse_args() -> argparse.Namespace:
    cfg_inputs = CONFIG["inputs"]
    cfg_outputs = CONFIG["outputs"]
    cfg_columns = CONFIG["columns"]
    cfg_pipeline = CONFIG["pipeline"]

    parser = argparse.ArgumentParser(
        description="Extract person_id/post_id pairs from parquet mapping."
    )
    parser.add_argument(
        "--links-parquet",
        default=cfg_inputs["links_parquet"],
        help="Source parquet path, contains model_name and post_id columns",
    )
    parser.add_argument(
        "--ref-root",
        default=cfg_inputs["ref_root"],
        help="Reference root, folder name should match model_name/person_id",
    )
    parser.add_argument(
        "--post-root",
        default=cfg_inputs["post_root"],
        help="Post root, folder name should match post_id",
    )
    parser.add_argument(
        "--output-pairs-csv",
        default=cfg_outputs["pairs_csv"],
        help="Output CSV path, columns: person_id,post_id",
    )
    parser.add_argument(
        "--output-report-json",
        default=cfg_outputs["report_json"],
        help="Optional report json path",
    )
    parser.add_argument(
        "--output-ref-manifest-parquet",
        default=cfg_outputs["ref_manifest_parquet"],
        help="Optional output parquet for reference images manifest",
    )
    parser.add_argument(
        "--output-post-manifest-parquet",
        default=cfg_outputs["post_manifest_parquet"],
        help="Optional output parquet for post images manifest",
    )
    parser.add_argument(
        "--manifest-scope",
        choices=["pair-targeted", "all-folders"],
        default=cfg_pipeline["manifest_scope"],
        help=(
            "Manifest scope: pair-targeted scans only ids appearing in valid rows; "
            "all-folders scans all first-level folders"
        ),
    )
    parser.add_argument(
        "--model-column",
        default=cfg_columns["model_column"],
        help="Model/person column name in parquet",
    )
    parser.add_argument(
        "--post-column",
        default=cfg_columns["post_column"],
        help="Post column name in parquet",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=cfg_pipeline["batch_size"],
        help="Parquet iter batch size",
    )
    parser.add_argument(
        "--log-every-rows",
        type=int,
        default=cfg_pipeline["log_every_rows"],
        help="Progress log interval by source rows",
    )
    parser.add_argument(
        "--include-empty-folders",
        action=argparse.BooleanOptionalAction,
        default=cfg_pipeline["include_empty_folders"],
        help="If true, allow pairs even when folder exists but has zero image files",
    )
    parser.add_argument(
        "--validate-folders",
        action=argparse.BooleanOptionalAction,
        default=cfg_pipeline["validate_folders"],
        help="Validate that ref/post folders exist (and image count rules pass)",
    )
    parser.add_argument(
        "--dedupe-pairs",
        action=argparse.BooleanOptionalAction,
        default=cfg_pipeline["dedupe_pairs"],
        help="Dedupe by (person_id,post_id). Use --no-dedupe-pairs to export all rows",
    )
    parser.add_argument(
        "--recursive-scan",
        action=argparse.BooleanOptionalAction,
        default=cfg_pipeline["recursive_scan"],
        help="Scan images recursively under each model/post folder",
    )
    parser.add_argument(
        "--encoding",
        default=cfg_pipeline["encoding"],
        help="Output CSV encoding",
    )
    return parser.parse_args()


def clean_optional_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.lower() == "none":
        return None
    return text


def normalize_args(args: argparse.Namespace) -> None:
    args.links_parquet = clean_optional_text(args.links_parquet)
    args.ref_root = clean_optional_text(args.ref_root)
    args.post_root = clean_optional_text(args.post_root)
    args.output_pairs_csv = clean_optional_text(args.output_pairs_csv)
    args.output_report_json = clean_optional_text(args.output_report_json)
    args.output_ref_manifest_parquet = clean_optional_text(args.output_ref_manifest_parquet)
    args.output_post_manifest_parquet = clean_optional_text(args.output_post_manifest_parquet)
    args.model_column = clean_optional_text(args.model_column) or "model_name"
    args.post_column = clean_optional_text(args.post_column) or "post_id"
    args.encoding = clean_optional_text(args.encoding) or "utf-8"


def validate_args(args: argparse.Namespace) -> None:
    if not args.links_parquet:
        raise ValueError("links-parquet is required")
    if not args.output_pairs_csv:
        raise ValueError("output-pairs-csv is required")
    if args.batch_size <= 0:
        raise ValueError("batch-size must be > 0")
    if args.log_every_rows < 0:
        raise ValueError("log-every-rows must be >= 0")


def normalize_text(value: object) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    return text


def count_images_in_folder(folder: Path, recursive: bool) -> int:
    if recursive:
        iterator = folder.rglob("*")
    else:
        iterator = folder.glob("*")
    count = 0
    for path in iterator:
        if not path.is_file():
            continue
        if path.suffix.lower() in IMAGE_EXTS:
            count += 1
    return count


def scan_image_folders(root: Path, recursive: bool) -> FolderScan:
    if not root.exists():
        raise FileNotFoundError(f"root not found: {root}")
    if not root.is_dir():
        raise ValueError(f"root is not directory: {root}")

    image_count_by_folder: Dict[str, int] = {}
    folder_count = 0
    folders_with_images = 0
    image_count = 0

    for folder in sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name):
        name = folder.name.strip()
        if not name:
            continue
        folder_count += 1
        folder_images = count_images_in_folder(folder, recursive)
        image_count_by_folder[name] = folder_images
        if folder_images > 0:
            folders_with_images += 1
            image_count += folder_images

    return FolderScan(
        folder_count=folder_count,
        folders_with_images=folders_with_images,
        image_count=image_count,
        image_count_by_folder=image_count_by_folder,
    )


class PairStore:
    def __init__(self, db_path: Path) -> None:
        self.conn = sqlite3.connect(str(db_path), timeout=30.0)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA temp_store=MEMORY")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pairs (
                person_id TEXT NOT NULL,
                post_id TEXT NOT NULL,
                PRIMARY KEY (person_id, post_id)
            )
            """
        )
        self.conn.commit()

    def add_many(self, values: Iterable[Tuple[str, str]]) -> int:
        before = self.conn.total_changes
        self.conn.executemany(
            "INSERT OR IGNORE INTO pairs(person_id, post_id) VALUES (?, ?)",
            list(values),
        )
        self.conn.commit()
        after = self.conn.total_changes
        return int(after - before)

    def count(self) -> int:
        row = self.conn.execute("SELECT COUNT(*) FROM pairs").fetchone()
        return int(row[0]) if row is not None else 0

    def write_csv(self, output_csv: Path, encoding: str) -> int:
        output_csv.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with open(output_csv, "w", newline="", encoding=encoding) as fp:
            writer = csv.writer(fp)
            writer.writerow(["person_id", "post_id"])
            cursor = self.conn.execute(
                "SELECT person_id, post_id FROM pairs ORDER BY post_id, person_id"
            )
            for person_id, post_id in cursor:
                writer.writerow([person_id, post_id])
                written += 1
        return written

    def close(self) -> None:
        self.conn.close()


def top_counter(counter: Counter, limit: int = 20) -> List[Tuple[str, int]]:
    return [(str(k), int(v)) for k, v in counter.most_common(limit)]


def iter_image_paths(folder: Path, recursive: bool) -> Iterable[Path]:
    if recursive:
        candidates = folder.rglob("*")
    else:
        candidates = folder.glob("*")
    image_paths = [
        p
        for p in candidates
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    ]
    image_paths.sort(key=lambda p: p.as_posix())
    for path in image_paths:
        yield path


def iter_target_folder_ids(root: Path, target_ids: Optional[Set[str]]) -> Iterable[str]:
    if target_ids is None:
        folders = sorted((p for p in root.iterdir() if p.is_dir()), key=lambda p: p.name)
        for folder in folders:
            folder_id = folder.name.strip()
            if folder_id:
                yield folder_id
        return

    for folder_id in sorted(target_ids):
        if folder_id:
            yield folder_id


def write_reference_manifest_parquet(
    ref_root: Path,
    output_path: Path,
    target_ref_ids: Optional[Set[str]],
    recursive: bool,
) -> ManifestStats:
    schema = pa.schema(
        [
            pa.field("reference_id", pa.string()),
            pa.field("reference_image_path", pa.string()),
        ]
    )

    stats = ManifestStats()
    rows: List[dict] = []
    writer: Optional[pq.ParquetWriter] = None

    def flush_rows() -> None:
        nonlocal writer
        if not rows:
            return
        table = pa.Table.from_pylist(rows, schema=schema)
        if writer is None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            writer = pq.ParquetWriter(str(output_path), schema, compression="zstd")
        writer.write_table(table, row_group_size=4096)
        rows.clear()

    try:
        for reference_id in iter_target_folder_ids(ref_root, target_ref_ids):
            stats.folder_candidates += 1
            folder = ref_root / reference_id
            if not folder.exists() or not folder.is_dir():
                stats.missing_folders += 1
                continue

            stats.folders_scanned += 1
            for image_path in iter_image_paths(folder, recursive):
                rows.append(
                    {
                        "reference_id": reference_id,
                        "reference_image_path": str(image_path.resolve()),
                    }
                )
                stats.image_rows += 1
                if len(rows) >= 10_000:
                    flush_rows()

        flush_rows()
        if writer is None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            empty_table = pa.Table.from_pylist([], schema=schema)
            pq.write_table(empty_table, str(output_path), compression="zstd")
    finally:
        if writer is not None:
            writer.close()

    return stats


def write_post_manifest_parquet(
    post_root: Path,
    output_path: Path,
    target_post_ids: Optional[Set[str]],
    recursive: bool,
) -> ManifestStats:
    schema = pa.schema(
        [
            pa.field("post_id", pa.string()),
            pa.field("post_image_id", pa.string()),
            pa.field("post_image_path", pa.string()),
        ]
    )

    stats = ManifestStats()
    rows: List[dict] = []
    writer: Optional[pq.ParquetWriter] = None

    def flush_rows() -> None:
        nonlocal writer
        if not rows:
            return
        table = pa.Table.from_pylist(rows, schema=schema)
        if writer is None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            writer = pq.ParquetWriter(str(output_path), schema, compression="zstd")
        writer.write_table(table, row_group_size=4096)
        rows.clear()

    try:
        for post_id in iter_target_folder_ids(post_root, target_post_ids):
            stats.folder_candidates += 1
            folder = post_root / post_id
            if not folder.exists() or not folder.is_dir():
                stats.missing_folders += 1
                continue

            stats.folders_scanned += 1
            for image_path in iter_image_paths(folder, recursive):
                image_rel = image_path.relative_to(post_root).as_posix()
                rows.append(
                    {
                        "post_id": post_id,
                        "post_image_id": image_rel,
                        "post_image_path": str(image_path.resolve()),
                    }
                )
                stats.image_rows += 1
                if len(rows) >= 10_000:
                    flush_rows()

        flush_rows()
        if writer is None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            empty_table = pa.Table.from_pylist([], schema=schema)
            pq.write_table(empty_table, str(output_path), compression="zstd")
    finally:
        if writer is not None:
            writer.close()

    return stats


def main() -> None:
    args = parse_args()
    normalize_args(args)
    validate_args(args)

    links_parquet = Path(args.links_parquet).expanduser().resolve()
    ref_root = Path(args.ref_root).expanduser().resolve() if args.ref_root else None
    post_root = Path(args.post_root).expanduser().resolve() if args.post_root else None
    output_pairs_csv = Path(args.output_pairs_csv).expanduser().resolve()
    output_report_json = (
        Path(args.output_report_json).expanduser().resolve()
        if args.output_report_json
        else None
    )
    output_ref_manifest = (
        Path(args.output_ref_manifest_parquet).expanduser().resolve()
        if args.output_ref_manifest_parquet
        else None
    )
    output_post_manifest = (
        Path(args.output_post_manifest_parquet).expanduser().resolve()
        if args.output_post_manifest_parquet
        else None
    )

    if not links_parquet.exists():
        raise FileNotFoundError(f"links parquet not found: {links_parquet}")

    if output_ref_manifest is not None and ref_root is None:
        raise ValueError("--ref-root is required when --output-ref-manifest-parquet is set")
    if output_post_manifest is not None and post_root is None:
        raise ValueError("--post-root is required when --output-post-manifest-parquet is set")

    print("=" * 80)
    print("Extract pairs from parquet mapping")
    print("=" * 80)
    print(f"links parquet : {links_parquet}")
    print(f"ref root      : {ref_root}")
    print(f"post root     : {post_root}")
    print(f"output pairs  : {output_pairs_csv}")
    print(f"validate      : {args.validate_folders}")
    print(f"dedupe        : {args.dedupe_pairs}")
    print(f"manifest scope: {args.manifest_scope}")
    if output_ref_manifest:
        print(f"ref manifest  : {output_ref_manifest}")
    if output_post_manifest:
        print(f"post manifest : {output_post_manifest}")
    if output_report_json:
        print(f"output report : {output_report_json}")

    start_time = time.time()

    ref_scan: Optional[FolderScan] = None
    post_scan: Optional[FolderScan] = None
    ref_map: Dict[str, int] = {}
    post_map: Dict[str, int] = {}
    manifest_requested = output_ref_manifest is not None or output_post_manifest is not None
    total_steps = 5 if manifest_requested else 4

    if args.validate_folders:
        if ref_root is None:
            raise ValueError("--ref-root is required when --validate-folders is enabled")
        if post_root is None:
            raise ValueError("--post-root is required when --validate-folders is enabled")

        print("-" * 80)
        print(f"[1/{total_steps}] 扫描参考图目录...")
        ref_scan = scan_image_folders(ref_root, recursive=args.recursive_scan)
        print(
            f"ref folders={ref_scan.folder_count}, "
            f"folders_with_images={ref_scan.folders_with_images}, "
            f"images={ref_scan.image_count}"
        )

        print(f"[2/{total_steps}] 扫描 post 图目录...")
        post_scan = scan_image_folders(post_root, recursive=args.recursive_scan)
        print(
            f"post folders={post_scan.folder_count}, "
            f"folders_with_images={post_scan.folders_with_images}, "
            f"images={post_scan.image_count}"
        )

        ref_map = ref_scan.image_count_by_folder
        post_map = post_scan.image_count_by_folder
    else:
        print("-" * 80)
        print(f"[1/{total_steps}] 跳过目录扫描（--no-validate-folders）")
        print(f"[2/{total_steps}] 跳过目录扫描（--no-validate-folders）")

    stats = ExtractStats()
    missing_ref_names: Counter = Counter()
    missing_post_ids: Counter = Counter()
    manifest_ref_ids: Set[str] = set()
    manifest_post_ids: Set[str] = set()
    ref_manifest_stats: Optional[ManifestStats] = None
    post_manifest_stats: Optional[ManifestStats] = None

    output_pairs_csv.parent.mkdir(parents=True, exist_ok=True)
    raw_output_fp = None
    raw_writer = None

    with tempfile.TemporaryDirectory(prefix="pairs_extract_") as temp_dir:
        store = None
        if args.dedupe_pairs:
            db_path = Path(temp_dir) / "pairs.sqlite3"
            store = PairStore(db_path)
        else:
            raw_output_fp = open(
                output_pairs_csv,
                "w",
                newline="",
                encoding=args.encoding,
            )
            raw_writer = csv.writer(raw_output_fp)
            raw_writer.writerow(["person_id", "post_id"])

        try:
            print(f"[3/{total_steps}] 读取 parquet 并提取有效 pair...")
            pf = pq.ParquetFile(links_parquet)
            source_columns = set(pf.schema.names)

            if args.model_column not in source_columns:
                raise ValueError(
                    f"Missing model column '{args.model_column}' in parquet. "
                    f"columns={sorted(source_columns)}"
                )
            if args.post_column not in source_columns:
                raise ValueError(
                    f"Missing post column '{args.post_column}' in parquet. "
                    f"columns={sorted(source_columns)}"
                )

            for batch in pf.iter_batches(
                batch_size=args.batch_size,
                columns=[args.model_column, args.post_column],
            ):
                data = batch.to_pydict()
                models = data[args.model_column]
                posts = data[args.post_column]

                valid_pairs: List[Tuple[str, str]] = []
                for model_name, post_id in zip(models, posts):
                    stats.total_rows += 1

                    person_id = normalize_text(model_name)
                    pid = normalize_text(post_id)
                    if person_id is None or pid is None:
                        stats.null_rows += 1
                        continue

                    if args.validate_folders:
                        ref_count = ref_map.get(person_id)
                        if ref_count is None:
                            stats.missing_ref_folder_rows += 1
                            missing_ref_names[person_id] += 1
                            continue

                        if not args.include_empty_folders and ref_count <= 0:
                            stats.missing_ref_images_rows += 1
                            missing_ref_names[person_id] += 1
                            continue

                        post_count = post_map.get(pid)
                        if post_count is None:
                            stats.missing_post_folder_rows += 1
                            missing_post_ids[pid] += 1
                            continue

                        if not args.include_empty_folders and post_count <= 0:
                            stats.missing_post_images_rows += 1
                            missing_post_ids[pid] += 1
                            continue

                    stats.valid_rows += 1
                    valid_pairs.append((person_id, pid))
                    manifest_ref_ids.add(person_id)
                    manifest_post_ids.add(pid)

                if valid_pairs:
                    if args.dedupe_pairs:
                        if store is None:
                            raise RuntimeError("internal error: store is None in dedupe mode")
                        added = store.add_many(valid_pairs)
                        stats.unique_pairs += added
                    else:
                        if raw_writer is None:
                            raise RuntimeError("internal error: raw_writer is None")
                        for person_id, pid in valid_pairs:
                            raw_writer.writerow([person_id, pid])
                        stats.output_rows += len(valid_pairs)

                if (
                    args.log_every_rows > 0
                    and stats.total_rows % args.log_every_rows < len(models)
                ):
                    elapsed = time.time() - start_time
                    speed = stats.total_rows / max(elapsed, 1e-6)
                    if args.dedupe_pairs:
                        out_rows = stats.unique_pairs
                    else:
                        out_rows = stats.output_rows
                    print(
                        f"  processed={stats.total_rows:,}, "
                        f"valid={stats.valid_rows:,}, output={out_rows:,}, "
                        f"speed={speed:,.0f} rows/s"
                    )

            if args.dedupe_pairs:
                stats.duplicate_pairs_dropped = max(stats.valid_rows - stats.unique_pairs, 0)
                stats.output_rows = stats.unique_pairs
            else:
                stats.duplicate_pairs_dropped = 0

            print(f"[4/{total_steps}] 写出 pairs.csv...")
            if args.dedupe_pairs:
                if store is None:
                    raise RuntimeError("internal error: store is None in final write")
                written = store.write_csv(output_pairs_csv, encoding=args.encoding)
                if written != stats.unique_pairs:
                    print(
                        f"[warn] written rows ({written}) != unique pairs ({stats.unique_pairs})"
                    )
            else:
                if raw_output_fp is None:
                    raise RuntimeError("internal error: raw_output_fp is None")
                raw_output_fp.flush()
                written = stats.output_rows

            if manifest_requested:
                print(f"[{total_steps}/{total_steps}] 生成路径 manifest parquet...")
                target_ref_ids: Optional[Set[str]]
                target_post_ids: Optional[Set[str]]
                if args.manifest_scope == "all-folders":
                    target_ref_ids = None
                    target_post_ids = None
                else:
                    target_ref_ids = manifest_ref_ids
                    target_post_ids = manifest_post_ids

                if output_ref_manifest is not None:
                    if ref_root is None:
                        raise ValueError(
                            "--ref-root is required when writing ref manifest parquet"
                        )
                    ref_manifest_stats = write_reference_manifest_parquet(
                        ref_root=ref_root,
                        output_path=output_ref_manifest,
                        target_ref_ids=target_ref_ids,
                        recursive=args.recursive_scan,
                    )
                    print(
                        "  ref manifest: "
                        f"rows={ref_manifest_stats.image_rows:,}, "
                        f"folders_scanned={ref_manifest_stats.folders_scanned:,}, "
                        f"missing_folders={ref_manifest_stats.missing_folders:,}"
                    )

                if output_post_manifest is not None:
                    if post_root is None:
                        raise ValueError(
                            "--post-root is required when writing post manifest parquet"
                        )
                    post_manifest_stats = write_post_manifest_parquet(
                        post_root=post_root,
                        output_path=output_post_manifest,
                        target_post_ids=target_post_ids,
                        recursive=args.recursive_scan,
                    )
                    print(
                        "  post manifest: "
                        f"rows={post_manifest_stats.image_rows:,}, "
                        f"folders_scanned={post_manifest_stats.folders_scanned:,}, "
                        f"missing_folders={post_manifest_stats.missing_folders:,}"
                    )

        finally:
            if store is not None:
                store.close()
            if raw_output_fp is not None:
                raw_output_fp.close()

    elapsed = time.time() - start_time
    print("-" * 80)
    print("Done")
    print(f"source rows                 : {stats.total_rows:,}")
    print(f"valid rows                  : {stats.valid_rows:,}")
    print(f"unique pairs                : {stats.unique_pairs:,}")
    print(f"output rows                 : {stats.output_rows:,}")
    print(f"duplicate pairs dropped     : {stats.duplicate_pairs_dropped:,}")
    print(f"null rows                   : {stats.null_rows:,}")
    print(f"missing ref folder rows     : {stats.missing_ref_folder_rows:,}")
    print(f"missing ref image rows      : {stats.missing_ref_images_rows:,}")
    print(f"missing post folder rows    : {stats.missing_post_folder_rows:,}")
    print(f"missing post image rows     : {stats.missing_post_images_rows:,}")
    print(f"elapsed seconds             : {elapsed:.2f}")
    print(f"output pairs csv            : {output_pairs_csv}")
    if output_ref_manifest is not None:
        print(f"output ref manifest parquet : {output_ref_manifest}")
    if output_post_manifest is not None:
        print(f"output post manifest parquet: {output_post_manifest}")

    if output_report_json:
        output_report_json.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "inputs": {
                "links_parquet": str(links_parquet),
                "ref_root": str(ref_root),
                "post_root": str(post_root),
                "manifest_scope": args.manifest_scope,
            },
            "scan": {
                "ref": {
                    "folder_count": ref_scan.folder_count if ref_scan else 0,
                    "folders_with_images": ref_scan.folders_with_images if ref_scan else 0,
                    "image_count": ref_scan.image_count if ref_scan else 0,
                },
                "post": {
                    "folder_count": post_scan.folder_count if post_scan else 0,
                    "folders_with_images": post_scan.folders_with_images if post_scan else 0,
                    "image_count": post_scan.image_count if post_scan else 0,
                },
            },
            "stats": {
                "total_rows": stats.total_rows,
                "valid_rows": stats.valid_rows,
                "unique_pairs": stats.unique_pairs,
                "output_rows": stats.output_rows,
                "duplicate_pairs_dropped": stats.duplicate_pairs_dropped,
                "null_rows": stats.null_rows,
                "missing_ref_folder_rows": stats.missing_ref_folder_rows,
                "missing_ref_images_rows": stats.missing_ref_images_rows,
                "missing_post_folder_rows": stats.missing_post_folder_rows,
                "missing_post_images_rows": stats.missing_post_images_rows,
                "elapsed_seconds": elapsed,
            },
            "top_missing_ref_names": top_counter(missing_ref_names),
            "top_missing_post_ids": top_counter(missing_post_ids),
            "output_pairs_csv": str(output_pairs_csv),
            "manifests": {
                "output_ref_manifest_parquet": str(output_ref_manifest)
                if output_ref_manifest is not None
                else None,
                "output_post_manifest_parquet": str(output_post_manifest)
                if output_post_manifest is not None
                else None,
                "ref": {
                    "folder_candidates": ref_manifest_stats.folder_candidates
                    if ref_manifest_stats
                    else 0,
                    "folders_scanned": ref_manifest_stats.folders_scanned
                    if ref_manifest_stats
                    else 0,
                    "missing_folders": ref_manifest_stats.missing_folders
                    if ref_manifest_stats
                    else 0,
                    "image_rows": ref_manifest_stats.image_rows if ref_manifest_stats else 0,
                },
                "post": {
                    "folder_candidates": post_manifest_stats.folder_candidates
                    if post_manifest_stats
                    else 0,
                    "folders_scanned": post_manifest_stats.folders_scanned
                    if post_manifest_stats
                    else 0,
                    "missing_folders": post_manifest_stats.missing_folders
                    if post_manifest_stats
                    else 0,
                    "image_rows": post_manifest_stats.image_rows if post_manifest_stats else 0,
                },
            },
        }
        with open(output_report_json, "w", encoding="utf-8") as fp:
            json.dump(report, fp, ensure_ascii=False, indent=2)
        print(f"output report json          : {output_report_json}")


if __name__ == "__main__":
    main()
