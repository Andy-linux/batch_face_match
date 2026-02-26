"""
从 post metadata parquet 生成 batch_face_match 所需输入（URL 模式）。

一、输入列（可在 CONFIG["inputs"] 中配置）
- post_id
- downloaded_count
- models（支持 list / JSON 字符串 / 逗号分隔字符串）

二、可生成输出
- pairs.csv：人物 ID（person_id/reference_id）和 post_id 的映射池（pool）
- runtime_pairs.csv：按可用 ref/post 过滤后的运行任务集（默认开启）
- post_images.csv：post_id、image_id、image_path
- post_images manifest parquet
- ref_images manifest parquet（由本地 ref_root 扫描）
- missing_ref_ids.csv / missing_post_ids.csv：运行任务集过滤的缺失清单（可选）

三、配置方式
1) 直接修改下方 CONFIG（推荐新手）
2) 运行时通过命令行参数覆盖 CONFIG

四、输出开关
通过 pipeline 下 emit_* 开关控制要生成哪些文件；不需要的输出可跳过。

五、最小运行示例
python build_url_inputs_from_metadata.py \
  --metadata-parquet /mnt/media/insightface/media_items_post_metadata.parquet

六、URL 生成模板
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
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple
from urllib.parse import quote

import pyarrow as pa
import pyarrow.parquet as pq

# -----------------------------------------------------------------------------
# 配置区：可以直接改这里；命令行参数会覆盖这里的默认值
# -----------------------------------------------------------------------------

CONFIG = {
    "inputs": {
        # 源数据 parquet 路径（必填）
        "metadata_parquet": "/mnt/media/insightface/media_items_post_metadata.parquet",
        # 源 parquet 里 post_id 对应的列名
        "post_id_column": "post_id",
        # 源 parquet 里下载数量对应的列名
        "downloaded_count_column": "downloaded_count",
        # 源 parquet 里模型/人物列表对应的列名
        "models_column": "models",
        # 可选：只处理该 CSV 中的 post_id；CSV 必须有 post_id 列
        "target_post_ids_csv": None,
        # 可选：本地参考图根目录（生成 ref manifest 时必填）
        "ref_root": "input/ref",
    },
    "outputs": {
        # 输出：pairs 映射池（全量池）
        "pairs_csv": "input/pairs_all.csv",
        # 输出：pairs 运行任务集（按可用 ref/post 自动过滤）
        "runtime_pairs_csv": "input/pairs_runtime.csv",
        # 输出：post_images.csv（给 batch_face_match 使用）
        "post_images_csv": "input/post_images_all.csv",
        # 可选输出：post manifest parquet（可给 batch_face_match 使用）
        "post_manifest_parquet": "input/post_images_all_manifest.parquet",
        # 可选输出：ref manifest parquet（可给 batch_face_match 使用）
        "ref_manifest_parquet": "input/ref_images_avatar_manifest.parquet",
        # 可选输出：运行任务集过滤时缺失 ref_id 清单
        "missing_ref_ids_csv": "output/missing_ref_ids.csv",
        # 可选输出：运行任务集过滤时缺失 post_id 清单
        "missing_post_ids_csv": "output/missing_post_ids.csv",
        # 输出：统计报告
        "report_json": "output/url_input_build_report.json",
    },
    "url": {
        # 图片缓存/静态服务根地址；为空时输出相对路径 post_id/image_name
        "cache_image_base_url": "https://data.example-media.test",
        # 图片扩展名（不带点或带点都可以）
        "image_extension": "webp",
        # 图片序号起始值（常见为 0）
        "image_index_start": 0,
        # image_id 取值方式：name=0.webp，stem=0
        "image_id_mode": "name",  # name | stem
    },
    "filters": {
        # downloaded_count 小于此值的记录会被过滤
        "min_downloaded_count": 1,
        # 每个 post 最多生成多少图片；0 表示不限
        "max_images_per_post": 0,  # 0 = unlimited
        # 最多处理多少个 post；0 表示不限
        "max_posts": 0,  # 0 = unlimited
    },
    "pipeline": {
        # pairs.csv 第一列列名：person_id 或 reference_id
        "pairs_id_column": "person_id",  # person_id | reference_id
        # 输出开关：不需要的输出可关闭
        "emit_pairs_csv": True,
        "emit_runtime_pairs_csv": True,
        "emit_post_images_csv": False,
        "emit_post_manifest_parquet": True,
        "emit_ref_manifest_parquet": True,
        # 运行任务集自动过滤：
        # - False: runtime pairs 直接等于 pairs 映射池
        # - True : runtime pairs 按可用 ref/post 自动过滤
        "auto_filter_runtime_pairs": True,
        # 运行任务集过滤范围：
        # - ref-only：只按可用 ref_id 过滤
        # - ref-and-post：按可用 ref_id + 可用 post_id 过滤
        "runtime_filter_scope": "ref-and-post",  # ref-only | ref-and-post
        # ref manifest 扫描范围：
        # - pair-targeted：仅扫描本次 pairs 中出现的 reference_id
        # - all-folders：扫描 ref_root 下全部一级目录
        "ref_manifest_scope": "pair-targeted",  # pair-targeted | all-folders
        # 生成 ref manifest 时是否递归扫描子目录
        "ref_recursive_scan": True,
        # 按批读取 parquet 的批大小（越大越快但占内存更高）
        "batch_size": 500_000,
        # 每处理多少源行打印一次进度；0 表示不打印
        "log_every_rows": 1_000_000,
        # CSV 输出编码
        "encoding": "utf-8",
    },
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

@dataclass
class BuildStats:
    # 运行统计（会打印到终端并写入 report_json）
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
    ref_manifest_target_ids: int = 0
    ref_manifest_folder_candidates: int = 0
    ref_manifest_folders_scanned: int = 0
    ref_manifest_missing_folders: int = 0
    ref_manifest_empty_folders: int = 0
    ref_manifest_rows_generated: int = 0
    ref_manifest_rows_unique: int = 0
    ref_manifest_rows_duplicated: int = 0
    runtime_pairs_rows_written: int = 0
    runtime_pairs_rows_dropped_total: int = 0
    runtime_pairs_rows_dropped_missing_ref: int = 0
    runtime_pairs_rows_dropped_missing_post: int = 0
    runtime_pairs_unique_ref_ids: int = 0
    runtime_pairs_unique_post_ids: int = 0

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
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reference_images (
                reference_id TEXT NOT NULL,
                reference_image_path TEXT NOT NULL,
                PRIMARY KEY (reference_id, reference_image_path)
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

    def add_reference_images(self, rows: Iterable[Tuple[str, str]]) -> int:
        before = self.conn.total_changes
        self.conn.executemany(
            "INSERT OR IGNORE INTO reference_images(reference_id, reference_image_path) VALUES (?, ?)",
            list(rows),
        )
        self.conn.commit()
        return int(self.conn.total_changes - before)

    def list_reference_ids(self) -> List[str]:
        cursor = self.conn.execute("SELECT DISTINCT id_value FROM pairs ORDER BY id_value")
        result: List[str] = []
        for value, in cursor:
            token = clean_optional_text(value)
            if token is not None:
                result.append(token)
        return result

    def list_available_reference_ids(self) -> List[str]:
        cursor = self.conn.execute(
            "SELECT DISTINCT reference_id FROM reference_images ORDER BY reference_id"
        )
        result: List[str] = []
        for value, in cursor:
            token = clean_optional_text(value)
            if token is not None:
                result.append(token)
        return result

    def list_available_post_ids(self) -> List[str]:
        cursor = self.conn.execute("SELECT DISTINCT post_id FROM post_images ORDER BY post_id")
        result: List[str] = []
        for value, in cursor:
            token = clean_optional_text(value)
            if token is not None:
                result.append(token)
        return result

    def iter_pairs(self) -> Iterable[Tuple[str, str]]:
        cursor = self.conn.execute("SELECT id_value, post_id FROM pairs ORDER BY post_id, id_value")
        for id_value, post_id in cursor:
            yield str(id_value), str(post_id)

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

    def write_reference_manifest_parquet(
        self,
        output_path: Path,
        row_group_size: int = 8192,
    ) -> int:
        schema = pa.schema(
            [
                pa.field("reference_id", pa.string()),
                pa.field("reference_image_path", pa.string()),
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
                "SELECT reference_id, reference_image_path "
                "FROM reference_images ORDER BY reference_id, reference_image_path"
            )
            for reference_id, reference_image_path in cursor:
                rows.append(
                    {
                        "reference_id": str(reference_id),
                        "reference_image_path": str(reference_image_path),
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
    parser.add_argument("--ref-root", default=cfg_inputs["ref_root"])

    parser.add_argument("--output-pairs-csv", default=cfg_outputs["pairs_csv"])
    parser.add_argument(
        "--output-runtime-pairs-csv",
        default=cfg_outputs["runtime_pairs_csv"],
    )
    parser.add_argument("--output-post-images-csv", default=cfg_outputs["post_images_csv"])
    parser.add_argument(
        "--output-post-manifest-parquet",
        default=cfg_outputs["post_manifest_parquet"],
    )
    parser.add_argument(
        "--output-ref-manifest-parquet",
        default=cfg_outputs["ref_manifest_parquet"],
    )
    parser.add_argument(
        "--output-missing-ref-ids-csv",
        default=cfg_outputs["missing_ref_ids_csv"],
    )
    parser.add_argument(
        "--output-missing-post-ids-csv",
        default=cfg_outputs["missing_post_ids_csv"],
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
    parser.add_argument(
        "--emit-pairs-csv",
        action=argparse.BooleanOptionalAction,
        default=cfg_pipeline["emit_pairs_csv"],
        help="Enable writing pairs CSV",
    )
    parser.add_argument(
        "--emit-runtime-pairs-csv",
        action=argparse.BooleanOptionalAction,
        default=cfg_pipeline["emit_runtime_pairs_csv"],
        help="Enable writing filtered runtime pairs CSV",
    )
    parser.add_argument(
        "--emit-post-images-csv",
        action=argparse.BooleanOptionalAction,
        default=cfg_pipeline["emit_post_images_csv"],
        help="Enable writing post_images CSV",
    )
    parser.add_argument(
        "--emit-post-manifest-parquet",
        action=argparse.BooleanOptionalAction,
        default=cfg_pipeline["emit_post_manifest_parquet"],
        help="Enable writing post manifest parquet",
    )
    parser.add_argument(
        "--emit-ref-manifest-parquet",
        action=argparse.BooleanOptionalAction,
        default=cfg_pipeline["emit_ref_manifest_parquet"],
        help="Enable writing reference manifest parquet",
    )
    parser.add_argument(
        "--auto-filter-runtime-pairs",
        action=argparse.BooleanOptionalAction,
        default=cfg_pipeline["auto_filter_runtime_pairs"],
        help="Filter runtime pairs by available ref/post ids",
    )
    parser.add_argument(
        "--runtime-filter-scope",
        choices=["ref-only", "ref-and-post"],
        default=cfg_pipeline["runtime_filter_scope"],
        help="Runtime pairs filter scope",
    )
    parser.add_argument(
        "--ref-manifest-scope",
        choices=["pair-targeted", "all-folders"],
        default=cfg_pipeline["ref_manifest_scope"],
        help="Reference manifest scope: ids from pairs or all folders",
    )
    parser.add_argument(
        "--ref-recursive-scan",
        action=argparse.BooleanOptionalAction,
        default=cfg_pipeline["ref_recursive_scan"],
        help="Scan reference images recursively when building ref manifest",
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
    args.ref_root = clean_optional_text(args.ref_root)

    args.output_pairs_csv = clean_optional_text(args.output_pairs_csv)
    args.output_runtime_pairs_csv = clean_optional_text(args.output_runtime_pairs_csv)
    args.output_post_images_csv = clean_optional_text(args.output_post_images_csv)
    args.output_post_manifest_parquet = clean_optional_text(args.output_post_manifest_parquet)
    args.output_ref_manifest_parquet = clean_optional_text(args.output_ref_manifest_parquet)
    args.output_missing_ref_ids_csv = clean_optional_text(args.output_missing_ref_ids_csv)
    args.output_missing_post_ids_csv = clean_optional_text(args.output_missing_post_ids_csv)
    args.output_report_json = clean_optional_text(args.output_report_json)

    args.cache_image_base_url = clean_optional_text(args.cache_image_base_url)
    if args.cache_image_base_url:
        args.cache_image_base_url = args.cache_image_base_url.rstrip("/")
    args.image_extension = (clean_optional_text(args.image_extension) or "webp").lower().lstrip(".")

    args.runtime_filter_scope = clean_optional_text(args.runtime_filter_scope) or "ref-and-post"
    args.ref_manifest_scope = clean_optional_text(args.ref_manifest_scope) or "pair-targeted"
    args.encoding = clean_optional_text(args.encoding) or "utf-8"

def validate_args(args: argparse.Namespace) -> None:
    if not args.metadata_parquet:
        raise ValueError("metadata-parquet is required")

    if not (
        args.emit_pairs_csv
        or args.emit_runtime_pairs_csv
        or args.emit_post_images_csv
        or args.emit_post_manifest_parquet
        or args.emit_ref_manifest_parquet
    ):
        raise ValueError("At least one emit-* output switch must be enabled")

    if args.emit_pairs_csv and not args.output_pairs_csv:
        raise ValueError("output-pairs-csv is required when emit-pairs-csv is enabled")
    if args.emit_runtime_pairs_csv and not args.output_runtime_pairs_csv:
        raise ValueError(
            "output-runtime-pairs-csv is required when emit-runtime-pairs-csv is enabled"
        )
    if args.emit_post_images_csv and not args.output_post_images_csv:
        raise ValueError(
            "output-post-images-csv is required when emit-post-images-csv is enabled"
        )
    if args.emit_post_manifest_parquet and not args.output_post_manifest_parquet:
        raise ValueError(
            "output-post-manifest-parquet is required when emit-post-manifest-parquet is enabled"
        )
    if args.emit_ref_manifest_parquet and not args.output_ref_manifest_parquet:
        raise ValueError(
            "output-ref-manifest-parquet is required when emit-ref-manifest-parquet is enabled"
        )
    if args.emit_ref_manifest_parquet and not args.ref_root:
        raise ValueError("ref-root is required when emit-ref-manifest-parquet is enabled")

    if args.runtime_filter_scope not in {"ref-only", "ref-and-post"}:
        raise ValueError("runtime-filter-scope must be one of: ref-only, ref-and-post")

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

    if args.ref_manifest_scope not in {"pair-targeted", "all-folders"}:
        raise ValueError("ref-manifest-scope must be one of: pair-targeted, all-folders")

    need_ref_index = (
        args.emit_ref_manifest_parquet
        or (
            args.emit_runtime_pairs_csv
            and args.auto_filter_runtime_pairs
        )
    )
    if need_ref_index and not args.ref_root:
        raise ValueError("ref-root is required when runtime ref filtering is enabled")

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
    """解析 models 字段，兼容多种格式，输出去重后的字符串列表。"""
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
    """读取目标 post_id 白名单；若未提供路径则返回 None（不过滤）。"""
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

def iter_image_paths(folder: Path, recursive: bool) -> Iterable[Path]:
    candidates = folder.rglob("*") if recursive else folder.glob("*")
    image_paths = [
        path
        for path in candidates
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    ]
    image_paths.sort(key=lambda path: path.as_posix())
    for path in image_paths:
        yield path

def build_reference_manifest_into_store(
    store: TempStore,
    ref_root: Path,
    target_reference_ids: Optional[Set[str]],
    recursive: bool,
) -> Dict[str, int]:
    stats = {
        "target_ids": 0,
        "folder_candidates": 0,
        "folders_scanned": 0,
        "missing_folders": 0,
        "empty_folders": 0,
        "rows_generated": 0,
        "rows_unique": 0,
        "rows_duplicated": 0,
    }

    candidate_ids: List[str] = []
    if target_reference_ids is None:
        folders = sorted((path for path in ref_root.iterdir() if path.is_dir()), key=lambda p: p.name)
        for folder in folders:
            token = clean_optional_text(folder.name)
            if token is not None:
                candidate_ids.append(token)
    else:
        candidate_ids = sorted(
            token
            for token in (clean_optional_text(item) for item in target_reference_ids)
            if token is not None
        )

    stats["target_ids"] = len(candidate_ids)

    for idx, reference_id in enumerate(candidate_ids, 1):
        stats["folder_candidates"] += 1
        folder = ref_root / reference_id
        if not folder.exists() or not folder.is_dir():
            stats["missing_folders"] += 1
            continue

        stats["folders_scanned"] += 1
        rows = [(reference_id, str(path.resolve())) for path in iter_image_paths(folder, recursive)]

        if not rows:
            stats["empty_folders"] += 1
            continue

        stats["rows_generated"] += len(rows)
        added = store.add_reference_images(rows)
        stats["rows_unique"] += int(added)
        stats["rows_duplicated"] += max(len(rows) - int(added), 0)

        if idx % 1000 == 0:
            print(
                f"  ref folders scanned={idx:,}/{len(candidate_ids):,}, "
                f"rows_unique={stats['rows_unique']:,}"
            )

    return stats

def write_single_column_csv(
    output_path: Optional[Path],
    column_name: str,
    values: Iterable[str],
    encoding: str,
) -> int:
    if output_path is None:
        return 0

    normalized = sorted(
        token
        for token in (clean_optional_text(value) for value in values)
        if token is not None
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding=encoding) as fp:
        writer = csv.writer(fp)
        writer.writerow([column_name])
        for token in normalized:
            writer.writerow([token])
    return len(normalized)

def write_runtime_pairs_csv_from_store(
    store: TempStore,
    output_path: Path,
    id_column_name: str,
    encoding: str,
    valid_reference_ids: Optional[Set[str]],
    valid_post_ids: Optional[Set[str]],
    missing_ref_ids_csv: Optional[Path],
    missing_post_ids_csv: Optional[Path],
) -> Dict[str, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stats = {
        "rows_written": 0,
        "rows_dropped_total": 0,
        "rows_dropped_missing_ref": 0,
        "rows_dropped_missing_post": 0,
        "unique_ref_ids": 0,
        "unique_post_ids": 0,
        "missing_ref_ids": 0,
        "missing_post_ids": 0,
    }

    missing_ref_ids: Set[str] = set()
    missing_post_ids: Set[str] = set()
    kept_ref_ids: Set[str] = set()
    kept_post_ids: Set[str] = set()

    with open(output_path, "w", newline="", encoding=encoding) as fp:
        writer = csv.writer(fp)
        writer.writerow([id_column_name, "post_id"])

        for reference_id, post_id in store.iter_pairs():
            missing_ref = valid_reference_ids is not None and reference_id not in valid_reference_ids
            missing_post = valid_post_ids is not None and post_id not in valid_post_ids

            if missing_ref or missing_post:
                stats["rows_dropped_total"] += 1
                if missing_ref:
                    stats["rows_dropped_missing_ref"] += 1
                    missing_ref_ids.add(reference_id)
                if missing_post:
                    stats["rows_dropped_missing_post"] += 1
                    missing_post_ids.add(post_id)
                continue

            writer.writerow([reference_id, post_id])
            stats["rows_written"] += 1
            kept_ref_ids.add(reference_id)
            kept_post_ids.add(post_id)

    stats["unique_ref_ids"] = len(kept_ref_ids)
    stats["unique_post_ids"] = len(kept_post_ids)

    stats["missing_ref_ids"] = write_single_column_csv(
        output_path=missing_ref_ids_csv,
        column_name="reference_id",
        values=missing_ref_ids,
        encoding=encoding,
    )
    stats["missing_post_ids"] = write_single_column_csv(
        output_path=missing_post_ids_csv,
        column_name="post_id",
        values=missing_post_ids,
        encoding=encoding,
    )
    return stats

def build_image_rows_for_post(
    post_id: str,
    downloaded_count: int,
    base_url: Optional[str],
    image_extension: str,
    image_index_start: int,
    image_id_mode: str,
    max_images_per_post: int,
) -> List[Tuple[str, str, str]]:
    """按 post 的 downloaded_count 生成 (post_id, image_id, image_path) 列表。"""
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
    # 主流程：参数准备 -> 逐批读取 parquet -> 去重落盘 -> 输出统计与报告
    args = parse_args()
    normalize_args(args)
    validate_args(args)

    metadata_path = Path(args.metadata_parquet)
    if not metadata_path.exists():
        raise FileNotFoundError(f"metadata parquet not found: {metadata_path}")

    target_post_ids = load_target_post_ids(args.target_post_ids_csv)

    need_ref_index = bool(
        args.emit_ref_manifest_parquet
        or (args.emit_runtime_pairs_csv and args.auto_filter_runtime_pairs)
    )
    ref_root = Path(args.ref_root).expanduser().resolve() if args.ref_root else None
    if need_ref_index:
        if ref_root is None:
            raise ValueError("ref-root is required when runtime ref filtering is enabled")
        if not ref_root.exists() or not ref_root.is_dir():
            raise FileNotFoundError(f"ref root not found or not directory: {ref_root}")

    output_pairs_csv = Path(args.output_pairs_csv) if args.output_pairs_csv else None
    output_runtime_pairs_csv = (
        Path(args.output_runtime_pairs_csv) if args.output_runtime_pairs_csv else None
    )
    output_post_images_csv = Path(args.output_post_images_csv) if args.output_post_images_csv else None
    output_post_manifest_parquet = (
        Path(args.output_post_manifest_parquet) if args.output_post_manifest_parquet else None
    )
    output_ref_manifest_parquet = (
        Path(args.output_ref_manifest_parquet) if args.output_ref_manifest_parquet else None
    )
    output_missing_ref_ids_csv = (
        Path(args.output_missing_ref_ids_csv) if args.output_missing_ref_ids_csv else None
    )
    output_missing_post_ids_csv = (
        Path(args.output_missing_post_ids_csv) if args.output_missing_post_ids_csv else None
    )
    output_report_json = Path(args.output_report_json) if args.output_report_json else None

    print("=" * 80)
    print("Build URL-mode input files from metadata parquet")
    print("=" * 80)
    print(f"metadata parquet      : {metadata_path}")
    print(f"post_id column        : {args.post_id_column}")
    print(f"downloaded_count col  : {args.downloaded_count_column}")
    print(f"models column         : {args.models_column}")
    print(
        "emit outputs         : "
        f"pairs_csv={args.emit_pairs_csv}, "
        f"runtime_pairs_csv={args.emit_runtime_pairs_csv}, "
        f"post_images_csv={args.emit_post_images_csv}, "
        f"post_manifest={args.emit_post_manifest_parquet}, "
        f"ref_manifest={args.emit_ref_manifest_parquet}"
    )
    if args.emit_pairs_csv and output_pairs_csv is not None:
        print(f"pairs csv             : {output_pairs_csv}")
    if args.emit_runtime_pairs_csv and output_runtime_pairs_csv is not None:
        print(f"runtime pairs csv     : {output_runtime_pairs_csv}")
        print(f"runtime auto filter   : {args.auto_filter_runtime_pairs}")
        if args.auto_filter_runtime_pairs:
            print(f"runtime filter scope  : {args.runtime_filter_scope}")
            if output_missing_ref_ids_csv is not None:
                print(f"missing ref ids csv   : {output_missing_ref_ids_csv}")
            if args.runtime_filter_scope == "ref-and-post" and output_missing_post_ids_csv is not None:
                print(f"missing post ids csv  : {output_missing_post_ids_csv}")
    if args.emit_post_images_csv and output_post_images_csv is not None:
        print(f"post_images csv       : {output_post_images_csv}")
    if args.emit_post_manifest_parquet and output_post_manifest_parquet is not None:
        print(f"post manifest parquet : {output_post_manifest_parquet}")
    if args.emit_ref_manifest_parquet and output_ref_manifest_parquet is not None:
        print(f"ref root              : {ref_root}")
        print(f"ref manifest parquet  : {output_ref_manifest_parquet}")
        print(f"ref manifest scope    : {args.ref_manifest_scope}")
        print(f"ref recursive scan    : {args.ref_recursive_scan}")
    if output_report_json:
        print(f"report json           : {output_report_json}")
    if target_post_ids is not None:
        print(f"target post ids       : {len(target_post_ids)}")

    start = time.time()
    stats = BuildStats()
    selected_post_ids: Set[str] = set()
    written_pairs = 0
    written_runtime_pairs = 0
    written_post_images = 0
    written_post_manifest = 0
    written_ref_manifest = 0
    written_missing_ref_ids = 0
    written_missing_post_ids = 0
    need_pairs_store = bool(
        args.emit_pairs_csv
        or args.emit_runtime_pairs_csv
        or (need_ref_index and args.ref_manifest_scope == "pair-targeted")
    )
    need_post_store = bool(
        args.emit_post_images_csv
        or args.emit_post_manifest_parquet
        or (
            args.emit_runtime_pairs_csv
            and args.auto_filter_runtime_pairs
            and args.runtime_filter_scope == "ref-and-post"
        )
    )
    need_ref_store = bool(need_ref_index)

    with tempfile.TemporaryDirectory(prefix="build_url_inputs_") as temp_dir:
        store = TempStore(Path(temp_dir) / "work.sqlite3")
        try:
            pf = pq.ParquetFile(str(metadata_path))
            # 对 list/string 等嵌套列，pf.schema.names 可能只暴露 element，
            # 这里使用 schema_arrow.names 来校验顶层列名更可靠。
            source_columns = set(pf.schema_arrow.names)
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

                    if need_pairs_store:
                        pair_rows = [(model_id, post_id) for model_id in models]
                        stats.pair_rows_generated += len(pair_rows)
                        added_pairs = store.add_pairs(pair_rows)
                        stats.pair_rows_unique += added_pairs
                        stats.pair_rows_duplicated += max(len(pair_rows) - added_pairs, 0)

                    if need_post_store:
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
            if args.emit_pairs_csv:
                if output_pairs_csv is None:
                    raise RuntimeError("internal error: output_pairs_csv is None")
                written_pairs = store.write_pairs_csv(
                    output_path=output_pairs_csv,
                    id_column_name=args.pairs_id_column,
                    encoding=args.encoding,
                )
            else:
                print("  skip pairs csv: emit-pairs-csv is disabled")

            if args.emit_post_images_csv:
                if output_post_images_csv is None:
                    raise RuntimeError("internal error: output_post_images_csv is None")
                written_post_images = store.write_post_images_csv(
                    output_path=output_post_images_csv,
                    encoding=args.encoding,
                )
            else:
                print("  skip post_images csv: emit-post-images-csv is disabled")

            if args.emit_post_manifest_parquet:
                if output_post_manifest_parquet is None:
                    raise RuntimeError("internal error: output_post_manifest_parquet is None")
                written_post_manifest = store.write_post_manifest_parquet(output_post_manifest_parquet)
            else:
                print("  skip post manifest parquet: emit-post-manifest-parquet is disabled")

            if need_ref_store:
                if ref_root is None:
                    raise RuntimeError("internal error: ref_root is None")

                target_reference_ids: Optional[Set[str]]
                if args.ref_manifest_scope == "all-folders":
                    target_reference_ids = None
                else:
                    target_reference_ids = set(store.list_reference_ids())

                ref_manifest_build_stats = build_reference_manifest_into_store(
                    store=store,
                    ref_root=ref_root,
                    target_reference_ids=target_reference_ids,
                    recursive=bool(args.ref_recursive_scan),
                )

                stats.ref_manifest_target_ids = int(ref_manifest_build_stats["target_ids"])
                stats.ref_manifest_folder_candidates = int(
                    ref_manifest_build_stats["folder_candidates"]
                )
                stats.ref_manifest_folders_scanned = int(
                    ref_manifest_build_stats["folders_scanned"]
                )
                stats.ref_manifest_missing_folders = int(
                    ref_manifest_build_stats["missing_folders"]
                )
                stats.ref_manifest_empty_folders = int(ref_manifest_build_stats["empty_folders"])
                stats.ref_manifest_rows_generated = int(ref_manifest_build_stats["rows_generated"])
                stats.ref_manifest_rows_unique = int(ref_manifest_build_stats["rows_unique"])
                stats.ref_manifest_rows_duplicated = int(ref_manifest_build_stats["rows_duplicated"])

                if args.emit_ref_manifest_parquet:
                    if output_ref_manifest_parquet is None:
                        raise RuntimeError("internal error: output_ref_manifest_parquet is None")
                    written_ref_manifest = store.write_reference_manifest_parquet(
                        output_ref_manifest_parquet
                    )
                else:
                    print(
                        "  skip ref manifest parquet: emit-ref-manifest-parquet is disabled "
                        "(ref index kept for runtime pairs filtering)"
                    )
            else:
                print("  skip ref index build: not required by current outputs")

            if args.emit_runtime_pairs_csv:
                if output_runtime_pairs_csv is None:
                    raise RuntimeError("internal error: output_runtime_pairs_csv is None")

                valid_reference_ids: Optional[Set[str]] = None
                valid_post_ids: Optional[Set[str]] = None

                if args.auto_filter_runtime_pairs:
                    valid_reference_ids = set(store.list_available_reference_ids())
                    if args.runtime_filter_scope == "ref-and-post":
                        valid_post_ids = set(store.list_available_post_ids())

                runtime_stats = write_runtime_pairs_csv_from_store(
                    store=store,
                    output_path=output_runtime_pairs_csv,
                    id_column_name=args.pairs_id_column,
                    encoding=args.encoding,
                    valid_reference_ids=valid_reference_ids,
                    valid_post_ids=valid_post_ids,
                    missing_ref_ids_csv=(
                        output_missing_ref_ids_csv if args.auto_filter_runtime_pairs else None
                    ),
                    missing_post_ids_csv=(
                        output_missing_post_ids_csv
                        if args.auto_filter_runtime_pairs and args.runtime_filter_scope == "ref-and-post"
                        else None
                    ),
                )

                stats.runtime_pairs_rows_written = int(runtime_stats["rows_written"])
                stats.runtime_pairs_rows_dropped_total = int(runtime_stats["rows_dropped_total"])
                stats.runtime_pairs_rows_dropped_missing_ref = int(
                    runtime_stats["rows_dropped_missing_ref"]
                )
                stats.runtime_pairs_rows_dropped_missing_post = int(
                    runtime_stats["rows_dropped_missing_post"]
                )
                stats.runtime_pairs_unique_ref_ids = int(runtime_stats["unique_ref_ids"])
                stats.runtime_pairs_unique_post_ids = int(runtime_stats["unique_post_ids"])

                written_runtime_pairs = int(runtime_stats["rows_written"])
                written_missing_ref_ids = int(runtime_stats["missing_ref_ids"])
                written_missing_post_ids = int(runtime_stats["missing_post_ids"])
            else:
                print("  skip runtime pairs csv: emit-runtime-pairs-csv is disabled")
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
    if need_ref_store:
        print(f"ref target ids          : {stats.ref_manifest_target_ids:,}")
        print(f"ref folder candidates   : {stats.ref_manifest_folder_candidates:,}")
        print(f"ref folders scanned     : {stats.ref_manifest_folders_scanned:,}")
        print(f"ref missing folders     : {stats.ref_manifest_missing_folders:,}")
        print(f"ref empty folders       : {stats.ref_manifest_empty_folders:,}")
        print(f"ref rows generated      : {stats.ref_manifest_rows_generated:,}")
        print(f"ref rows unique         : {stats.ref_manifest_rows_unique:,}")
        print(f"ref rows duplicated     : {stats.ref_manifest_rows_duplicated:,}")
    if args.emit_runtime_pairs_csv:
        print(f"runtime rows written    : {stats.runtime_pairs_rows_written:,}")
        print(f"runtime dropped total   : {stats.runtime_pairs_rows_dropped_total:,}")
        print(f"runtime drop missingref : {stats.runtime_pairs_rows_dropped_missing_ref:,}")
        print(f"runtime drop missingpost: {stats.runtime_pairs_rows_dropped_missing_post:,}")
        print(f"runtime unique refs     : {stats.runtime_pairs_unique_ref_ids:,}")
        print(f"runtime unique posts    : {stats.runtime_pairs_unique_post_ids:,}")
    print(f"elapsed seconds         : {elapsed:.2f}")
    if args.emit_pairs_csv and output_pairs_csv is not None:
        print(f"pairs csv               : {output_pairs_csv} (rows={written_pairs:,})")
    if args.emit_runtime_pairs_csv and output_runtime_pairs_csv is not None:
        print(
            "runtime pairs csv       : "
            f"{output_runtime_pairs_csv} (rows={written_runtime_pairs:,})"
        )
    if args.emit_post_images_csv and output_post_images_csv is not None:
        print(f"post images csv         : {output_post_images_csv} (rows={written_post_images:,})")
    if args.emit_post_manifest_parquet and output_post_manifest_parquet is not None:
        print(
            "post manifest parquet   : "
            f"{output_post_manifest_parquet} (rows={written_post_manifest:,})"
        )
    if args.emit_ref_manifest_parquet and output_ref_manifest_parquet is not None:
        print(
            "ref manifest parquet    : "
            f"{output_ref_manifest_parquet} (rows={written_ref_manifest:,})"
        )
    if args.emit_runtime_pairs_csv and args.auto_filter_runtime_pairs:
        if output_missing_ref_ids_csv is not None:
            print(
                "missing ref ids csv     : "
                f"{output_missing_ref_ids_csv} (rows={written_missing_ref_ids:,})"
            )
        if args.runtime_filter_scope == "ref-and-post" and output_missing_post_ids_csv is not None:
            print(
                "missing post ids csv    : "
                f"{output_missing_post_ids_csv} (rows={written_missing_post_ids:,})"
            )

    if output_report_json is not None:
        output_report_json.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "inputs": {
                "metadata_parquet": str(metadata_path),
                "post_id_column": args.post_id_column,
                "downloaded_count_column": args.downloaded_count_column,
                "models_column": args.models_column,
                "target_post_ids_csv": args.target_post_ids_csv,
                "ref_root": str(ref_root) if ref_root is not None else None,
            },
            "url": {
                "cache_image_base_url": args.cache_image_base_url,
                "image_extension": args.image_extension,
                "image_index_start": args.image_index_start,
                "image_id_mode": args.image_id_mode,
            },
            "generation": {
                "emit_pairs_csv": bool(args.emit_pairs_csv),
                "emit_runtime_pairs_csv": bool(args.emit_runtime_pairs_csv),
                "emit_post_images_csv": bool(args.emit_post_images_csv),
                "emit_post_manifest_parquet": bool(args.emit_post_manifest_parquet),
                "emit_ref_manifest_parquet": bool(args.emit_ref_manifest_parquet),
                "auto_filter_runtime_pairs": bool(args.auto_filter_runtime_pairs),
                "runtime_filter_scope": args.runtime_filter_scope,
                "ref_manifest_scope": args.ref_manifest_scope,
                "ref_recursive_scan": bool(args.ref_recursive_scan),
            },
            "filters": {
                "min_downloaded_count": args.min_downloaded_count,
                "max_images_per_post": args.max_images_per_post,
                "max_posts": args.max_posts,
            },
            "outputs": {
                "pairs_csv": str(output_pairs_csv)
                if args.emit_pairs_csv and output_pairs_csv is not None
                else None,
                "runtime_pairs_csv": str(output_runtime_pairs_csv)
                if args.emit_runtime_pairs_csv and output_runtime_pairs_csv is not None
                else None,
                "post_images_csv": str(output_post_images_csv)
                if args.emit_post_images_csv and output_post_images_csv is not None
                else None,
                "post_manifest_parquet": str(output_post_manifest_parquet)
                if args.emit_post_manifest_parquet and output_post_manifest_parquet is not None
                else None,
                "ref_manifest_parquet": str(output_ref_manifest_parquet)
                if args.emit_ref_manifest_parquet and output_ref_manifest_parquet is not None
                else None,
                "missing_ref_ids_csv": str(output_missing_ref_ids_csv)
                if args.emit_runtime_pairs_csv
                and args.auto_filter_runtime_pairs
                and output_missing_ref_ids_csv is not None
                else None,
                "missing_post_ids_csv": str(output_missing_post_ids_csv)
                if args.emit_runtime_pairs_csv
                and args.auto_filter_runtime_pairs
                and args.runtime_filter_scope == "ref-and-post"
                and output_missing_post_ids_csv is not None
                else None,
                "written_pairs": written_pairs,
                "written_runtime_pairs": written_runtime_pairs,
                "written_post_images": written_post_images,
                "written_post_manifest": written_post_manifest,
                "written_ref_manifest": written_ref_manifest,
                "written_missing_ref_ids": written_missing_ref_ids,
                "written_missing_post_ids": written_missing_post_ids,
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
                "ref_manifest_target_ids": stats.ref_manifest_target_ids,
                "ref_manifest_folder_candidates": stats.ref_manifest_folder_candidates,
                "ref_manifest_folders_scanned": stats.ref_manifest_folders_scanned,
                "ref_manifest_missing_folders": stats.ref_manifest_missing_folders,
                "ref_manifest_empty_folders": stats.ref_manifest_empty_folders,
                "ref_manifest_rows_generated": stats.ref_manifest_rows_generated,
                "ref_manifest_rows_unique": stats.ref_manifest_rows_unique,
                "ref_manifest_rows_duplicated": stats.ref_manifest_rows_duplicated,
                "runtime_pairs_rows_written": stats.runtime_pairs_rows_written,
                "runtime_pairs_rows_dropped_total": stats.runtime_pairs_rows_dropped_total,
                "runtime_pairs_rows_dropped_missing_ref": (
                    stats.runtime_pairs_rows_dropped_missing_ref
                ),
                "runtime_pairs_rows_dropped_missing_post": (
                    stats.runtime_pairs_rows_dropped_missing_post
                ),
                "runtime_pairs_unique_ref_ids": stats.runtime_pairs_unique_ref_ids,
                "runtime_pairs_unique_post_ids": stats.runtime_pairs_unique_post_ids,
                "elapsed_seconds": elapsed,
            },
        }
        with open(output_report_json, "w", encoding="utf-8") as fp:
            json.dump(report, fp, ensure_ascii=False, indent=2)
        print(f"report json             : {output_report_json}")

if __name__ == "__main__":
    main()
