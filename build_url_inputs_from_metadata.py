"""
Build batch_face_match inputs from post metadata parquet (URL mode).

Expected source columns (configurable):
- post_id
- downloaded_count
- models  (list/json/csv-like string)

Outputs:
- pairs.csv (person_id/reference_id + post_id)
- post_images.csv (post_id + image_id + image_path)
- optional post_images manifest parquet

Use this when post images are loaded via URL template:
  {base_url}/{post_id}/{image_name}.webp
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sqlite3
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import quote

import pyarrow as pa
import pyarrow.parquet as pq

# -----------------------------------------------------------------------------
# Config Zone
# -----------------------------------------------------------------------------

CONFIG = {
    "inputs": {
        "metadata_parquet": r"\\192.168.1.114\fs\1000\nfs\7e10\media_items\post_metadata\media_items_post_metadata.parquet",
        "post_id_column": "post_id",
        "downloaded_count_column": "downloaded_count",
        "models_column": "models",
        "target_post_ids_csv": None,
    },
    "outputs": {
        "pairs_csv": "input/pairs.csv",
        "post_images_csv": "input/post_images.csv",
        "post_manifest_parquet": "input/post_images_manifest.parquet",
        "report_json": "output/url_input_build_report.json",
    },
    "url": {
        "cache_image_base_url": "https://data.example-media.test",
        "image_extension": "webp",
        "image_index_start": 0,
        "image_id_mode": "name",  # name | stem
    },
    "filters": {
        "min_downloaded_count": 1,
        "max_images_per_post": 0,  # 0 = unlimited
        "max_posts": 0,  # 0 = unlimited
    },
    "pipeline": {
        "pairs_id_column": "person_id",  # person_id | reference_id
        "batch_size": 200_000,
        "log_every_rows": 1_000_000,
        "encoding": "utf-8",
    },
}

@dataclass
class BuildStats:
    source_rows: int = 0
    selected_rows: int = 0
    selected_posts: int = 0
    selected_models: int = 0
    invalid_rows: int = 0
    filtered_target_post: int = 0
    filtered_downloaded_count: int = 0
    filtered_empty_models: int = 0
    filtered_max_posts: int = 0
    pair_rows_generated: int = 0
    pair_rows_unique: int = 0
    pair_rows_duplicated: int = 0
    image_rows_generated: int = 0
    image_rows_unique: int = 0
    image_rows_duplicated: int = 0

class TempStore:
    def __init__(self, db_path: Path) -> None:
        self.conn = sqlite3.connect(str(db_path), timeout=30.0)
        self.conn.execute("PRAGMA journal_mode=MEMORY")
        self.conn.execute("PRAGMA synchronous=OFF")
        self.conn.execute("PRAGMA temp_store=MEMORY")
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pairs (
                id_value TEXT NOT NULL,
                post_id TEXT NOT NULL,
                PRIMARY KEY (id_value, post_id)
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS post_images (
                post_id TEXT NOT NULL,
                image_id TEXT NOT NULL,
                image_path TEXT NOT NULL,
                PRIMARY KEY (post_id, image_id)
            )
            """
        )
        self.conn.commit()

    def add_pairs(self, rows: Iterable[Tuple[str, str]]) -> int:
        before = self.conn.total_changes
        self.conn.executemany(
            "INSERT OR IGNORE INTO pairs(id_value, post_id) VALUES (?, ?)",
            list(rows),
        )
        self.conn.commit()
        return int(self.conn.total_changes - before)

    def add_post_images(self, rows: Iterable[Tuple[str, str, str]]) -> int:
        before = self.conn.total_changes
        self.conn.executemany(
            "INSERT OR IGNORE INTO post_images(post_id, image_id, image_path) VALUES (?, ?, ?)",
            list(rows),
        )
        self.conn.commit()
        return int(self.conn.total_changes - before)

    def write_pairs_csv(self, output_path: Path, id_column_name: str, encoding: str) -> int:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with open(output_path, "w", newline="", encoding=encoding) as fp:
            writer = csv.writer(fp)
            writer.writerow([id_column_name, "post_id"])
            cursor = self.conn.execute(
                "SELECT id_value, post_id FROM pairs ORDER BY post_id, id_value"
            )
            for id_value, post_id in cursor:
                writer.writerow([id_value, post_id])
                written += 1
        return written

    def write_post_images_csv(self, output_path: Path, encoding: str) -> int:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        written = 0
        with open(output_path, "w", newline="", encoding=encoding) as fp:
            writer = csv.writer(fp)
            writer.writerow(["post_id", "image_id", "image_path"])
            cursor = self.conn.execute(
                "SELECT post_id, image_id, image_path "
                "FROM post_images ORDER BY post_id, image_id"
            )
            for post_id, image_id, image_path in cursor:
                writer.writerow([post_id, image_id, image_path])
                written += 1
        return written

    def write_post_manifest_parquet(self, output_path: Path, row_group_size: int = 8192) -> int:
        schema = pa.schema(
            [
                pa.field("post_id", pa.string()),
                pa.field("post_image_id", pa.string()),
                pa.field("post_image_path", pa.string()),
            ]
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)

        writer: Optional[pq.ParquetWriter] = None
        rows: List[dict] = []
        written = 0

        def flush_rows() -> None:
            nonlocal writer, written
            if not rows:
                return
            table = pa.Table.from_pylist(rows, schema=schema)
            if writer is None:
                writer = pq.ParquetWriter(str(output_path), schema, compression="zstd")
            writer.write_table(table, row_group_size=row_group_size)
            written += len(rows)
            rows.clear()

        try:
            cursor = self.conn.execute(
                "SELECT post_id, image_id, image_path "
                "FROM post_images ORDER BY post_id, image_id"
            )
            for post_id, image_id, image_path in cursor:
                rows.append(
                    {
                        "post_id": str(post_id),
                        "post_image_id": str(image_id),
                        "post_image_path": str(image_path),
                    }
                )
                if len(rows) >= 20_000:
                    flush_rows()

            flush_rows()
            if writer is None:
                empty_table = pa.Table.from_pylist([], schema=schema)
                pq.write_table(empty_table, str(output_path), compression="zstd")
        finally:
            if writer is not None:
                writer.close()

        return written

    def close(self) -> None:
        self.conn.close()

def clean_optional_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.lower() == "none":
        return None
    return text

def parse_args() -> argparse.Namespace:
    cfg_inputs = CONFIG["inputs"]
    cfg_outputs = CONFIG["outputs"]
    cfg_url = CONFIG["url"]
    cfg_filters = CONFIG["filters"]
    cfg_pipeline = CONFIG["pipeline"]

    parser = argparse.ArgumentParser(
        description="Build URL-mode input files from post metadata parquet"
    )
    parser.add_argument("--metadata-parquet", default=cfg_inputs["metadata_parquet"])
    parser.add_argument("--post-id-column", default=cfg_inputs["post_id_column"])
    parser.add_argument(
        "--downloaded-count-column",
        default=cfg_inputs["downloaded_count_column"],
    )
    parser.add_argument("--models-column", default=cfg_inputs["models_column"])
    parser.add_argument("--target-post-ids-csv", default=cfg_inputs["target_post_ids_csv"])

    parser.add_argument("--output-pairs-csv", default=cfg_outputs["pairs_csv"])
    parser.add_argument("--output-post-images-csv", default=cfg_outputs["post_images_csv"])
    parser.add_argument(
        "--output-post-manifest-parquet",
        default=cfg_outputs["post_manifest_parquet"],
    )
    parser.add_argument("--output-report-json", default=cfg_outputs["report_json"])

    parser.add_argument("--cache-image-base-url", default=cfg_url["cache_image_base_url"])
    parser.add_argument("--image-extension", default=cfg_url["image_extension"])
    parser.add_argument("--image-index-start", type=int, default=cfg_url["image_index_start"])
    parser.add_argument(
        "--image-id-mode",
        choices=["name", "stem"],
        default=cfg_url["image_id_mode"],
    )

    parser.add_argument(
        "--min-downloaded-count",
        type=int,
        default=cfg_filters["min_downloaded_count"],
    )
    parser.add_argument(
        "--max-images-per-post",
        type=int,
        default=cfg_filters["max_images_per_post"],
        help="0 means unlimited",
    )
    parser.add_argument(
        "--max-posts",
        type=int,
        default=cfg_filters["max_posts"],
        help="0 means unlimited",
    )

    parser.add_argument(
        "--pairs-id-column",
        choices=["person_id", "reference_id"],
        default=cfg_pipeline["pairs_id_column"],
    )
    parser.add_argument("--batch-size", type=int, default=cfg_pipeline["batch_size"])
    parser.add_argument("--log-every-rows", type=int, default=cfg_pipeline["log_every_rows"])
    parser.add_argument("--encoding", default=cfg_pipeline["encoding"])

    return parser.parse_args()

def normalize_args(args: argparse.Namespace) -> None:
    args.metadata_parquet = clean_optional_text(args.metadata_parquet)
    args.post_id_column = clean_optional_text(args.post_id_column) or "post_id"
    args.downloaded_count_column = (
        clean_optional_text(args.downloaded_count_column) or "downloaded_count"
    )
    args.models_column = clean_optional_text(args.models_column) or "models"
    args.target_post_ids_csv = clean_optional_text(args.target_post_ids_csv)

    args.output_pairs_csv = clean_optional_text(args.output_pairs_csv)
    args.output_post_images_csv = clean_optional_text(args.output_post_images_csv)
    args.output_post_manifest_parquet = clean_optional_text(args.output_post_manifest_parquet)
    args.output_report_json = clean_optional_text(args.output_report_json)

    args.cache_image_base_url = clean_optional_text(args.cache_image_base_url)
    if args.cache_image_base_url:
        args.cache_image_base_url = args.cache_image_base_url.rstrip("/")
    args.image_extension = (clean_optional_text(args.image_extension) or "webp").lower().lstrip(".")

    args.encoding = clean_optional_text(args.encoding) or "utf-8"

def validate_args(args: argparse.Namespace) -> None:
    if not args.metadata_parquet:
        raise ValueError("metadata-parquet is required")
    if not args.output_pairs_csv:
        raise ValueError("output-pairs-csv is required")
    if not args.output_post_images_csv:
        raise ValueError("output-post-images-csv is required")

    if args.batch_size <= 0:
        raise ValueError("batch-size must be > 0")
    if args.log_every_rows < 0:
        raise ValueError("log-every-rows must be >= 0")

    if args.min_downloaded_count < 0:
        raise ValueError("min-downloaded-count must be >= 0")
    if args.max_images_per_post < 0:
        raise ValueError("max-images-per-post must be >= 0")
    if args.max_posts < 0:
        raise ValueError("max-posts must be >= 0")

    if args.image_index_start < 0:
        raise ValueError("image-index-start must be >= 0")
    if not args.image_extension:
        raise ValueError("image-extension must not be empty")
    if "/" in args.image_extension or "\\" in args.image_extension:
        raise ValueError("image-extension must be a simple extension token")

def parse_non_negative_int(value: object) -> int:
    if value is None:
        return 0

    if isinstance(value, bool):
        return int(value)

    if isinstance(value, int):
        return max(value, 0)

    if isinstance(value, float):
        if math.isnan(value):
            return 0
        return max(int(value), 0)

    text = clean_optional_text(str(value))
    if text is None:
        return 0

    try:
        if "." in text:
            return max(int(float(text)), 0)
        return max(int(text), 0)
    except Exception:
        return 0

def parse_models_cell(value: object) -> List[str]:
    if value is None:
        return []

    items: List[object]
    if isinstance(value, (list, tuple, set)):
        items = list(value)
    elif hasattr(value, "tolist") and not isinstance(value, str):
        converted = value.tolist()  # type: ignore[attr-defined]
        if isinstance(converted, list):
            items = converted
        else:
            items = [converted]
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            return []

        if text.startswith("[") and text.endswith("]"):
            try:
                parsed = json.loads(text)
                if isinstance(parsed, list):
                    items = parsed
                else:
                    items = [parsed]
            except json.JSONDecodeError:
                items = [token.strip() for token in text.replace("|", ",").split(",")]
        elif "," in text or "|" in text:
            items = [token.strip() for token in text.replace("|", ",").split(",")]
        else:
            items = [text]
    else:
        items = [value]

    result: List[str] = []
    seen: Set[str] = set()
    for item in items:
        token = clean_optional_text(str(item) if item is not None else None)
        if token is None:
            continue
        if token in seen:
            continue
        seen.add(token)
        result.append(token)
    return result

def load_target_post_ids(csv_path: Optional[str]) -> Optional[Set[str]]:
    if not csv_path:
        return None
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"target post ids csv not found: {path}")

    with open(path, "r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames is None:
            raise ValueError(f"target post ids csv has no header: {path}")
        if "post_id" not in reader.fieldnames:
            raise ValueError(f"target post ids csv must contain post_id column: {path}")
        result = {
            post_id
            for row in reader
            for post_id in [clean_optional_text(row.get("post_id"))]
            if post_id is not None
        }
    return result

def build_image_rows_for_post(
    post_id: str,
    downloaded_count: int,
    base_url: Optional[str],
    image_extension: str,
    image_index_start: int,
    image_id_mode: str,
    max_images_per_post: int,
) -> List[Tuple[str, str, str]]:
    count = max(downloaded_count, 0)
    if max_images_per_post > 0:
        count = min(count, max_images_per_post)

    rows: List[Tuple[str, str, str]] = []
    for idx in range(image_index_start, image_index_start + count):
        stem = str(idx)
        image_name = f"{stem}.{image_extension}"
        image_id = image_name if image_id_mode == "name" else stem

        if base_url:
            post_token = quote(post_id, safe="")
            image_token = quote(image_name, safe="")
            image_path = f"{base_url.rstrip('/')}/{post_token}/{image_token}"
        else:
            image_path = f"{post_id}/{image_name}"

        rows.append((post_id, image_id, image_path))
    return rows

def main() -> None:
    args = parse_args()
    normalize_args(args)
    validate_args(args)

    metadata_path = Path(args.metadata_parquet)
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata parquet not found: {metadata_path}")

    target_post_ids = load_target_post_ids(args.target_post_ids_csv)

    output_pairs_csv = Path(args.output_pairs_csv)
    output_post_images_csv = Path(args.output_post_images_csv)
    output_post_manifest_parquet = (
        Path(args.output_post_manifest_parquet) if args.output_post_manifest_parquet else None
    )
    output_report_json = Path(args.output_report_json) if args.output_report_json else None

    print("=" * 80)
    print("Build URL-mode input files from metadata parquet")
    print("=" * 80)
    print(f"metadata parquet      : {metadata_path}")
    print(f"post_id column        : {args.post_id_column}")
    print(f"downloaded_count col  : {args.downloaded_count_column}")
    print(f"models column         : {args.models_column}")
    print(f"pairs csv             : {output_pairs_csv}")
    print(f"post_images csv       : {output_post_images_csv}")
    if output_post_manifest_parquet:
        print(f"post manifest parquet : {output_post_manifest_parquet}")
    if output_report_json:
        print(f"report json           : {output_report_json}")
    if target_post_ids is not None:
        print(f"target post ids       : {len(target_post_ids)}")

    start = time.time()
    stats = BuildStats()
    selected_post_ids: Set[str] = set()

    with tempfile.TemporaryDirectory(prefix="build_url_inputs_") as temp_dir:
        store = TempStore(Path(temp_dir) / "work.sqlite3")
        try:
            pf = pq.ParquetFile(str(metadata_path))
            source_columns = set(pf.schema.names)
            required = [args.post_id_column, args.downloaded_count_column, args.models_column]
            missing = [column for column in required if column not in source_columns]
            if missing:
                raise ValueError(
                    f"metadata parquet missing required columns {missing}; "
                    f"available columns={sorted(source_columns)}"
                )

            for batch in pf.iter_batches(
                batch_size=args.batch_size,
                columns=required,
            ):
                data = batch.to_pydict()
                post_ids = data[args.post_id_column]
                downloaded_counts = data[args.downloaded_count_column]
                model_values = data[args.models_column]

                for post_id_raw, count_raw, models_raw in zip(post_ids, downloaded_counts, model_values):
                    stats.source_rows += 1

                    post_id = clean_optional_text(str(post_id_raw) if post_id_raw is not None else None)
                    if post_id is None:
                        stats.invalid_rows += 1
                        continue

                    if target_post_ids is not None and post_id not in target_post_ids:
                        stats.filtered_target_post += 1
                        continue

                    downloaded_count = parse_non_negative_int(count_raw)
                    if downloaded_count < args.min_downloaded_count:
                        stats.filtered_downloaded_count += 1
                        continue

                    models = parse_models_cell(models_raw)
                    if not models:
                        stats.filtered_empty_models += 1
                        continue

                    if args.max_posts > 0 and post_id not in selected_post_ids:
                        if len(selected_post_ids) >= args.max_posts:
                            stats.filtered_max_posts += 1
                            continue

                    selected_post_ids.add(post_id)
                    stats.selected_rows += 1
                    stats.selected_models += len(models)

                    pair_rows = [(model_id, post_id) for model_id in models]
                    stats.pair_rows_generated += len(pair_rows)
                    added_pairs = store.add_pairs(pair_rows)
                    stats.pair_rows_unique += added_pairs
                    stats.pair_rows_duplicated += max(len(pair_rows) - added_pairs, 0)

                    image_rows = build_image_rows_for_post(
                        post_id=post_id,
                        downloaded_count=downloaded_count,
                        base_url=args.cache_image_base_url,
                        image_extension=args.image_extension,
                        image_index_start=args.image_index_start,
                        image_id_mode=args.image_id_mode,
                        max_images_per_post=args.max_images_per_post,
                    )
                    stats.image_rows_generated += len(image_rows)
                    added_images = store.add_post_images(image_rows)
                    stats.image_rows_unique += added_images
                    stats.image_rows_duplicated += max(len(image_rows) - added_images, 0)

                    if (
                        args.log_every_rows > 0
                        and stats.source_rows % args.log_every_rows < len(post_ids)
                    ):
                        elapsed = time.time() - start
                        speed = stats.source_rows / max(elapsed, 1e-6)
                        print(
                            f"  processed={stats.source_rows:,}, selected={stats.selected_rows:,}, "
                            f"pair_unique={stats.pair_rows_unique:,}, image_unique={stats.image_rows_unique:,}, "
                            f"speed={speed:,.0f} rows/s"
                        )

            stats.selected_posts = len(selected_post_ids)

            print("-" * 80)
            print("Writing outputs...")
            written_pairs = store.write_pairs_csv(
                output_path=output_pairs_csv,
                id_column_name=args.pairs_id_column,
                encoding=args.encoding,
            )
            written_post_images = store.write_post_images_csv(
                output_path=output_post_images_csv,
                encoding=args.encoding,
            )

            written_manifest = 0
            if output_post_manifest_parquet is not None:
                written_manifest = store.write_post_manifest_parquet(output_post_manifest_parquet)
        finally:
            store.close()

    elapsed = time.time() - start
    print("-" * 80)
    print("Done")
    print(f"source rows             : {stats.source_rows:,}")
    print(f"selected rows           : {stats.selected_rows:,}")
    print(f"selected posts          : {stats.selected_posts:,}")
    print(f"selected models         : {stats.selected_models:,}")
    print(f"invalid rows            : {stats.invalid_rows:,}")
    print(f"filtered target post    : {stats.filtered_target_post:,}")
    print(f"filtered downloaded_cnt : {stats.filtered_downloaded_count:,}")
    print(f"filtered empty models   : {stats.filtered_empty_models:,}")
    print(f"filtered max posts      : {stats.filtered_max_posts:,}")
    print(f"pair rows generated     : {stats.pair_rows_generated:,}")
    print(f"pair rows unique        : {stats.pair_rows_unique:,}")
    print(f"pair rows duplicated    : {stats.pair_rows_duplicated:,}")
    print(f"image rows generated    : {stats.image_rows_generated:,}")
    print(f"image rows unique       : {stats.image_rows_unique:,}")
    print(f"image rows duplicated   : {stats.image_rows_duplicated:,}")
    print(f"elapsed seconds         : {elapsed:.2f}")
    print(f"pairs csv               : {output_pairs_csv}")
    print(f"post images csv         : {output_post_images_csv}")
    if output_post_manifest_parquet is not None:
        print(f"post manifest parquet   : {output_post_manifest_parquet}")

    if output_report_json is not None:
        output_report_json.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "inputs": {
                "metadata_parquet": str(metadata_path),
                "post_id_column": args.post_id_column,
                "downloaded_count_column": args.downloaded_count_column,
                "models_column": args.models_column,
                "target_post_ids_csv": args.target_post_ids_csv,
            },
            "url": {
                "cache_image_base_url": args.cache_image_base_url,
                "image_extension": args.image_extension,
                "image_index_start": args.image_index_start,
                "image_id_mode": args.image_id_mode,
            },
            "filters": {
                "min_downloaded_count": args.min_downloaded_count,
                "max_images_per_post": args.max_images_per_post,
                "max_posts": args.max_posts,
            },
            "outputs": {
                "pairs_csv": str(output_pairs_csv),
                "post_images_csv": str(output_post_images_csv),
                "post_manifest_parquet": str(output_post_manifest_parquet)
                if output_post_manifest_parquet is not None
                else None,
            },
            "stats": {
                "source_rows": stats.source_rows,
                "selected_rows": stats.selected_rows,
                "selected_posts": stats.selected_posts,
                "selected_models": stats.selected_models,
                "invalid_rows": stats.invalid_rows,
                "filtered_target_post": stats.filtered_target_post,
                "filtered_downloaded_count": stats.filtered_downloaded_count,
                "filtered_empty_models": stats.filtered_empty_models,
                "filtered_max_posts": stats.filtered_max_posts,
                "pair_rows_generated": stats.pair_rows_generated,
                "pair_rows_unique": stats.pair_rows_unique,
                "pair_rows_duplicated": stats.pair_rows_duplicated,
                "image_rows_generated": stats.image_rows_generated,
                "image_rows_unique": stats.image_rows_unique,
                "image_rows_duplicated": stats.image_rows_duplicated,
                "elapsed_seconds": elapsed,
            },
        }
        with open(output_report_json, "w", encoding="utf-8") as fp:
            json.dump(report, fp, ensure_ascii=False, indent=2)
        print(f"report json             : {output_report_json}")

if __name__ == "__main__":
    main()
