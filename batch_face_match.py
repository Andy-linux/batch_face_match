"""
面向 reference-post 任务的批量人脸匹配流水线。

功能要点：
- 支持多人和多参考图（一个人可对应 1..N 张参考图）
- 面向大规模任务的两阶段处理：
  1) cache-post-faces：对 post 图片做检测并缓存 embedding
  2) match-from-cache：离线将参考图与缓存的人脸进行匹配
- full 模式可在一条命令中依次执行上述两个阶段
- 支持分片多文件 Parquet 输出与滚动写入
- 基于 SQLite（WAL）的断点续跑与幂等任务状态管理
- 基于现有关键点字段输出姿态代理特征（无需额外模型）

脚本面向大规模任务设计，避免在任务结束时一次性进行巨量写入。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import queue
import sqlite3
import threading
import time
import uuid
import zlib
from collections import OrderedDict, defaultdict, deque
from concurrent.futures import Future, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Dict,
    Iterable,
    Iterator,
    List,
    Optional,
    Sequence,
    Tuple,
)
from urllib.parse import quote, urlparse

import cv2
import numpy as np
import onnxruntime as ort
from numpy.linalg import norm

try:
    import requests
    from requests.adapters import HTTPAdapter
except Exception:
    requests = None
    HTTPAdapter = None

try:
    from urllib3.util import Retry
except Exception:
    Retry = None

try:
    ort.preload_dlls(cuda=True, cudnn=True, directory="")
except Exception:
    pass

from insightface.app import FaceAnalysis
from insightface.app.common import Face

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except Exception:
    pa = None
    pq = None

if TYPE_CHECKING:
    import pyarrow as pa_types
    import requests as requests_types

# -----------------------------------------------------------------------------
# 配置区
# -----------------------------------------------------------------------------

CONFIG = {
    "inputs": {
        # 参考图输入优先级（从高到低）：
        # 1) references_manifest_parquet（大规模推荐，启动更快，内存更稳）
        # 2) references_csv +/or references_root +/or reference_image（兜底）
        # 注意：当 references_manifest_parquet 非空时，其他参考图输入会被忽略。
        # 参考图 manifest 列要求：reference_id/person_id + reference_image_path/image_path
        "references_manifest_parquet": "input/ref_images_avatar_manifest.parquet",
        # 参考图 CSV（可选）：每行一张参考图路径与其 reference_id/person_id
        "references_csv": None,
        # 参考图目录根路径（可选）：默认按 <references_root>/<reference_id>/* 扫描
        "references_root": "input/ref",
        # 单图调试入口（可选）：仅用于快速测试，不建议大规模任务使用
        "reference_image": "input/test_post",
        # reference_image 对应的人物 ID（未设置时默认取 reference_image 文件名 stem）
        "reference_id": None,
        # 必填：配对池或运行任务集，需包含 post_id + (reference_id/person_id)
        "pairs_csv": "input/pairs_runtime.csv",
        # post 图输入优先级（从高到低）：
        # 1) post_images_manifest_parquet（大规模推荐）
        # 2) post_images_csv
        # 3) posts_root
        # 注意：当 post_images_manifest_parquet 非空时，post_images_csv/posts_root 会被忽略。
        "post_images_manifest_parquet": "input/post_images_all_manifest.parquet",
        # post 图 CSV（可选）：列要求 post_id + image_path（可带 post_image_id）
        "post_images_csv": None,
        # post 图目录根路径（可选）：默认按 <posts_root>/<post_id>/* 扫描
        "posts_root": "input/test_post",
        # 相对路径解析基准目录（输入/输出路径为相对路径时以此为基准）
        "path_base": ".",
    },
    "pipeline": {
        # 运行模式：
        # - full：先 cache-post-faces，再 match-from-cache
        # - cache-post-faces：只做 post 检测与缓存
        # - match-from-cache：只读取缓存做匹配
        "run_mode": "full",
        # 是否启用断点续跑（依赖 state_db）
        "resume": True,
        # resume=True 时是否强校验 stage key；True 更严格，False 更宽松
        "strict_stage_key": False,
        # 参考图参与范围：
        # - active-posts：只处理当前有 post 图任务的关联参考图（推荐）
        # - all-pairs：处理 pairs 中全部关联参考图
        "reference_scope": "active-posts",
        # 从 pairs.csv 载入 post_id 的上限；0 表示不限制（用于小流量试跑）
        "max_posts": 1000,
        # pairs 中 reference_id 不在 references 输入里的处理策略：skip | error
        "missing_ref_policy": "skip",
        # pairs 中 post_id 没有可用 post 图的处理策略：skip | emit | error
        "missing_post_policy": "skip",
        # 是否启用参考图 embedding 缓存（推荐开启）
        "reference_cache_enabled": True,
        # 运行状态数据库（用于 resume、任务状态与阶段状态）
        "state_db": "/mnt/cache/output/runtime_state.sqlite3",
        # 单任务最大重试次数
        "max_retries": 3,
        # 任务占位超时时间（秒）；超过后可被重新抢占处理
        "stale_running_seconds": 1800,
        # 每处理多少图片打印一次进度
        "log_every_images": 5000,
    },
    "output": {
        # 匹配结果输出根目录（结果 parquet 分片写入该目录）
        "result_root": "/mnt/cache/output/match_results",
        # cache-post-faces 阶段输出根目录
        "cache_root": "/mnt/cache/output/post_face_cache",
        # cache 检测汇总输出目录（扁平 parquet，便于直接消费）
        "cache_detection_summary_root": "/mnt/cache/output/cache_detection_summary",
        # 是否输出 cache 检测汇总（单独汇总 image/face 检测结果）
        "emit_cache_detection_summary": True,
        # 标注图输出根目录
        "annotated_image_root": "/mnt/cache/output/match_annotated_images",
        # 是否输出标注图（仅匹配阶段有效）
        "emit_annotated_images": False,
        # 标注图采样率（0~1，按 task_key 稳定采样；1 表示全量输出）
        "annotated_sample_rate": 0.0,
        # 参考图 embedding 缓存目录
        "reference_cache_root": "/mnt/cache/output/reference_embedding_cache",
        # match-from-cache 输入目录；为空时默认读取当前 run 的 cache 目录
        "cache_input_root": None,
        # 运行元信息输出路径（包含配置快照、统计和路径）
        "meta_json": "/mnt/cache/output/match_run_meta.json",
        # parquet 压缩算法
        "compression": "zstd",
        # 结果写入缓冲区触发落盘行数
        "flush_rows": 5000,
        # 单结果分片最大行数
        "max_rows_per_file": 300000,
        # 单结果分片最大体积（MB）
        "max_file_mb": 256,
        # 结果 parquet row group 大小
        "row_group_size": 16000,
        # cache 分片写入缓冲区触发落盘行数
        "cache_flush_rows": 50000,
        # 单 cache 分片最大行数
        "cache_max_rows_per_file": 500000,
        # 单 cache 分片最大体积（MB）
        "cache_max_file_mb": 1024,
        # cache parquet row group 大小
        "cache_row_group_size": 20000,
        # cache 分桶数量（按 post_id 稳定哈希）
        "cache_bucket_count": 1024,
        # 同时打开的 cache 分区 writer 上限（控制 FD 与内存）
        "max_open_cache_partitions": 128,
    },
    "io": {
        # 每个 GPU worker 的预取线程数
        "prefetch_workers": 64,
        # 每个 GPU worker 的预取并发窗口
        "prefetch_inflight": 256,
        # 每张 GPU 卡启动的 cache worker 数
        "cache_workers_per_gpu": 8,
        # 是否按 cache_workers_per_gpu 自动缩放每 worker 预取参数
        "cache_prefetch_autoscale": True,
        # 预取结果消费模式：fifo | as-completed
        "prefetch_consume_mode": "as-completed",
        # 远端取图 URL 基地址；为空时按 task.image_path 原值读取
        "cache_image_base_url": "https://data.example-media.test",
        # URL 模式下拼接的图片扩展名（不带点）
        "cache_image_extension": "webp",
        # HTTP 取图超时（秒）
        "cache_http_timeout": 30.0,
        # HTTP 重试次数
        "cache_http_retries": 5,
        # HTTP 退避系数
        "cache_http_backoff": 0.3,
        # 匹配阶段 CPU 侧 worker 数（用于消费 cache 行）
        "match_workers": 128,
        # 单图 reference 数量超过该阈值时才启用异步并发
        "match_ref_async_threshold": 4,
        # 匹配并发模式：refs（按参考图并发）| tasks（按图片任务并发）
        "match_parallel_mode": "tasks",
        # 是否启用 bucket 级 cache 预取流水线
        "match_bucket_prefetch": True,
        # 小 bucket 合并阈值（按图片任务数）；0 表示不合并
        "match_bucket_merge_min_images": 0,
        # GPU 设备列表，逗号分隔
        "gpu_device_ids": "0,1,2,3,4,5,6,7",
        # GPU 任务分发策略：post-hash（同 post 稳定落同卡）| round-robin
        "gpu_task_split": "post-hash",
        # GPU 结果回传队列上限
        "gpu_result_queue_size": 512,
    },
    "model": {
        # InsightFace 模型包名
        "model_pack": "buffalo_l",
        # 模型缓存根目录
        "model_root": ".cache/insightface",
        # 多尺度检测输入尺寸（逗号分隔）
        "det_sizes": "640x640,960x960",
        # 检测模式：fast（优先速度）| recall（优先召回）
        "det_mode": "recall",
        # 主检测阈值
        "det_thresh": 0.35,
        # 回退检测阈值（通常低于 det_thresh）
        "det_thresh_fallback": 0.20,
        # 是否启用左右翻转补检
        "enable_flip_pass": False,
        # 每张图最多保留多少人脸；0 表示不限制
        "max_faces_per_image": 0,
        # 检测结果去重 IoU 阈值
        "dedupe_iou": 0.55,
        # 最小人脸面积占比过滤阈值
        "min_face_area_ratio": 0.0004,
        # 最大宽高比过滤阈值（同时约束过扁/过长框）
        "max_bbox_aspect": 3.5,
        # 参考图低阈值补检阈值
        "reference_det_thresh": 0.10,
        # 小图补边比例（逗号分隔）
        "reference_pad_ratios": "0.5,1.0",
        # 参考图短边阈值：短边不超过该值时触发补边补检
        "reference_small_side_threshold": 384,
        # 多参考图聚合方式：max | mean
        "reference_agg": "max",
    },
    "decision": {
        # MATCH 判定阈值
        "match_threshold": 0.25,
        # MAYBE 判定阈值（低于 match_threshold，高于该值则为 MAYBE）
        "suspect_threshold": 0.15,
        # 是否输出图片内所有脸的比对结果（False 时仅输出最佳脸）
        "emit_all_faces": False,
        # 当 post 无图时是否按每个 reference 输出 POST_NO_IMAGES 行
        "emit_post_no_images_rows": True,
    },
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
RUN_MODES = {"full", "cache-post-faces", "match-from-cache"}
MAX_ANNOTATED_BASE_NAME_LENGTH = 160

# -----------------------------------------------------------------------------
# 数据模型
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class DetectPass:
    name: str
    input_size: Tuple[int, int]
    det_thresh: float
    flip: bool = False

@dataclass(frozen=True)
class ImageTask:
    post_id: str
    image_id: str
    image_path: str

    @property
    def task_key(self) -> str:
        return f"{self.post_id}::{self.image_id}"

@dataclass
class CacheTaskResult:
    task_key: str
    partition_key: str
    image_status: str
    rows: List[dict]
    face_rows: int
    success: bool
    error_code: Optional[str] = None
    error_message: Optional[str] = None

@dataclass
class ReferenceInfo:
    reference_id: str
    raw_paths: List[str]
    resolved_paths: List[str]
    valid_image_paths: List[str]
    valid_det_scores: List[float]
    embedding_matrix: Optional[np.ndarray]
    embedding_norms: Optional[np.ndarray]
    status: str
    error_message: str = ""

    @property
    def image_count(self) -> int:
        return len(self.resolved_paths)

    @property
    def valid_count(self) -> int:
        return len(self.valid_image_paths)

    @property
    def canonical_path(self) -> str:
        if not self.resolved_paths:
            return ""
        return self.resolved_paths[0]

    @property
    def best_det_score(self) -> Optional[float]:
        if not self.valid_det_scores:
            return None
        return float(max(self.valid_det_scores))

@dataclass
class RunContext:
    run_id: str
    run_utc: str
    run_date: str
    run_label: str
    result_run_dir: str
    cache_run_dir: str

    def to_json(self) -> str:
        return json.dumps(
            {
                "run_id": self.run_id,
                "run_utc": self.run_utc,
                "run_date": self.run_date,
                "run_label": self.run_label,
                "result_run_dir": self.result_run_dir,
                "cache_run_dir": self.cache_run_dir,
            },
            ensure_ascii=False,
        )

    @staticmethod
    def from_json(text: str) -> "RunContext":
        payload = json.loads(text)
        return RunContext(
            run_id=payload["run_id"],
            run_utc=payload["run_utc"],
            run_date=payload["run_date"],
            run_label=payload["run_label"],
            result_run_dir=payload["result_run_dir"],
            cache_run_dir=payload["cache_run_dir"],
        )

# -----------------------------------------------------------------------------
# 工具函数
# -----------------------------------------------------------------------------

def now_utc_iso() -> str:
    return datetime.now(timezone.utc).isoformat()

def clean_optional_text(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if text.lower() == "none":
        return None
    return text

def resolve_path(path_text: str, base_dir: Path) -> Path:
    path = Path(path_text)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path

def is_http_url(value: Optional[str]) -> bool:
    if value is None:
        return False
    lower = value.strip().lower()
    return lower.startswith("http://") or lower.startswith("https://")

def task_image_stem(task: ImageTask) -> str:
    for candidate in (task.image_id, task.image_path):
        text = clean_optional_text(candidate)
        if text is None:
            continue
        if is_http_url(text):
            parsed = urlparse(text)
            stem = Path(parsed.path).stem
        else:
            stem = Path(text).stem
        if stem:
            return stem
    fallback = clean_optional_text(task.image_id) or clean_optional_text(task.image_path)
    if fallback:
        fallback_stem = Path(fallback).stem
        if fallback_stem:
            return fallback_stem
    return stable_hash({"task_key": task.task_key})[:12]

def build_cache_image_url(task: ImageTask, base_url: str, extension: str) -> str:
    post_token = quote(task.post_id.strip("/"), safe="")
    image_name = f"{task_image_stem(task)}.{extension}"
    image_token = quote(image_name, safe="")
    return f"{base_url.rstrip('/')}/{post_token}/{image_token}"

def resolve_cache_image_source(
    task: ImageTask,
    base_dir: Path,
    image_base_url: Optional[str],
    image_extension: str,
) -> str:
    if image_base_url:
        return build_cache_image_url(task, image_base_url, image_extension)
    image_path = clean_optional_text(task.image_path) or task.image_path
    if is_http_url(image_path):
        return image_path
    return str(resolve_path(image_path, base_dir))

def derive_default_image_id(image_path: str) -> str:
    if is_http_url(image_path):
        parsed = urlparse(image_path)
        name = Path(parsed.path).name
    else:
        name = Path(image_path).name
    if name:
        return name
    return stable_hash({"image_path": image_path})[:12]

def decode_image_bytes(content: bytes) -> Optional[np.ndarray]:
    if not content:
        return None
    array = np.frombuffer(content, dtype=np.uint8)
    if array.size == 0:
        return None
    return cv2.imdecode(array, cv2.IMREAD_COLOR)

def create_http_session(
    pool_size: int,
    retries: int,
    backoff_seconds: float,
) -> "requests_types.Session":
    if requests is None or HTTPAdapter is None:
        raise RuntimeError("requests is required for HTTP image loading")
    session = requests.Session()
    adapter_kwargs: Dict[str, Any] = {
        "pool_connections": max(1, int(pool_size)),
        "pool_maxsize": max(1, int(pool_size)),
    }

    if Retry is not None:
        retry_kwargs = {
            "total": max(0, int(retries)),
            "connect": max(0, int(retries)),
            "read": max(0, int(retries)),
            "status": max(0, int(retries)),
            "backoff_factor": max(0.0, float(backoff_seconds)),
            "status_forcelist": (429, 500, 502, 503, 504),
            "raise_on_status": False,
        }
        try:
            retry_policy = Retry(
                allowed_methods=frozenset(["GET", "HEAD"]),
                **retry_kwargs,
            )
        except TypeError:
            retry_policy = Retry(
                method_whitelist=frozenset(["GET", "HEAD"]),  # type: ignore[arg-type]
                **retry_kwargs,
            )
        adapter_kwargs["max_retries"] = retry_policy
    else:
        adapter_kwargs["max_retries"] = max(0, int(retries))

    adapter = HTTPAdapter(**adapter_kwargs)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "batch-face-match/1.0"})
    return session

def load_image_from_http(
    url: str,
    session: "requests_types.Session",
    timeout_seconds: float,
) -> np.ndarray:
    response = session.get(url, timeout=max(0.1, float(timeout_seconds)))
    response.raise_for_status()
    image = decode_image_bytes(response.content)
    if image is None:
        raise RuntimeError(f"cv2.imdecode failed for URL: {url}")
    return image

def parse_det_sizes(value: str) -> List[Tuple[int, int]]:
    sizes: List[Tuple[int, int]] = []
    for token in value.split(","):
        token = token.strip().lower()
        if not token:
            continue
        if "x" in token:
            left, right = token.split("x", 1)
            width, height = int(left), int(right)
        else:
            width = height = int(token)
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid det size: {token}")
        sizes.append((width, height))
    if not sizes:
        raise ValueError("det-sizes is empty")
    return sizes

def parse_float_list(value: str) -> List[float]:
    values: List[float] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        number = float(token)
        if number <= 0:
            raise ValueError(f"Invalid float list value: {token}")
        values.append(number)
    return values

def parse_int_list(value: str) -> List[int]:
    values: List[int] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        number = int(token)
        values.append(number)
    return values

def stable_hash(payload: dict) -> str:
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(text.encode("utf-8")).hexdigest()

def stable_sample_by_key(task_key: str, sample_rate: float) -> bool:
    rate = float(sample_rate)
    if rate <= 0.0:
        return False
    if rate >= 1.0:
        return True
    digest = hashlib.sha1(task_key.encode("utf-8")).hexdigest()
    bucket = int(digest[:16], 16)
    return (bucket / float(0xFFFFFFFFFFFFFFFF)) < rate

def build_reference_profile_signature(
    args: argparse.Namespace,
    detect_passes: Sequence[DetectPass],
) -> str:
    payload = {
        "model_pack": args.model_pack,
        "det_sizes": [f"{p.input_size[0]}x{p.input_size[1]}" for p in detect_passes],
        "det_thresh": args.det_thresh,
        "det_thresh_fallback": args.det_thresh_fallback,
        "det_mode": args.det_mode,
        "reference_det_thresh": args.reference_det_thresh,
        "reference_pad_ratios": list(args.reference_pad_ratios),
        "reference_small_side_threshold": args.reference_small_side_threshold,
        "dedupe_iou": args.dedupe_iou,
        "min_face_area_ratio": args.min_face_area_ratio,
        "max_bbox_aspect": args.max_bbox_aspect,
        "max_faces_per_image": args.max_faces_per_image,
    }
    return stable_hash(payload)

class ReferenceEmbeddingCache:
    def __init__(
        self,
        root: Path,
        enabled: bool,
        profile_signature: str,
        model_pack: str,
    ) -> None:
        self.root = root
        self.enabled = bool(enabled)
        self.profile_signature = profile_signature
        self.model_pack = model_pack
        self.stats = {
            "hits": 0,
            "misses": 0,
            "writes": 0,
            "load_errors": 0,
            "write_errors": 0,
        }
        self._stats_lock = threading.Lock()
        if self.enabled:
            self.root.mkdir(parents=True, exist_ok=True)

    def _bump(self, key: str, value: int = 1) -> None:
        with self._stats_lock:
            self.stats[key] = int(self.stats.get(key, 0)) + int(value)

    def snapshot_stats(self) -> Dict[str, int]:
        with self._stats_lock:
            return {str(k): int(v) for k, v in self.stats.items()}

    def _cache_key(self, reference_id: str, image_path: str) -> str:
        path = Path(image_path)
        size = -1
        mtime_ns = -1
        try:
            stat = path.stat()
            size = int(stat.st_size)
            mtime_ns = int(stat.st_mtime_ns)
        except Exception:
            pass

        payload = {
            "reference_id": reference_id,
            "image_path": str(path),
            "size": size,
            "mtime_ns": mtime_ns,
            "profile": self.profile_signature,
            "model_pack": self.model_pack,
        }
        return stable_hash(payload)

    def _cache_file(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.npz"

    def load(
        self,
        reference_id: str,
        image_path: str,
    ) -> Optional[Tuple[np.ndarray, float]]:
        if not self.enabled:
            return None

        key = self._cache_key(reference_id, image_path)
        cache_path = self._cache_file(key)
        if not cache_path.exists():
            self._bump("misses")
            return None

        try:
            data = np.load(str(cache_path), allow_pickle=False)
            embedding = np.asarray(data["embedding"], dtype=np.float32)
            det_score = float(data["det_score"])
            if embedding.ndim != 1 or embedding.size == 0:
                raise ValueError("invalid embedding shape")
            self._bump("hits")
            return embedding, det_score
        except Exception:
            self._bump("load_errors")
            self._bump("misses")
            return None

    def save(
        self,
        reference_id: str,
        image_path: str,
        embedding: np.ndarray,
        det_score: float,
    ) -> None:
        if not self.enabled:
            return

        key = self._cache_key(reference_id, image_path)
        cache_path = self._cache_file(key)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_name(cache_path.name + ".tmp")

        try:
            with open(tmp_path, "wb") as fp:
                np.savez_compressed(
                    fp,
                    embedding=np.asarray(embedding, dtype=np.float32),
                    det_score=np.float32(det_score),
                )
            os.replace(str(tmp_path), str(cache_path))
            self._bump("writes")
        except Exception:
            self._bump("write_errors")
            try:
                if tmp_path.exists():
                    tmp_path.unlink()
            except Exception:
                pass

def stable_post_bucket(post_id: str, bucket_count: int) -> int:
    if bucket_count <= 1:
        return 0
    return zlib.crc32(post_id.encode("utf-8")) % bucket_count

def load_csv_rows(path: str, required_columns: Sequence[str]) -> Iterable[dict]:
    with open(path, "r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {path}")
        missing = [column for column in required_columns if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"CSV missing columns {missing}: {path}")
        for row in reader:
            cleaned = {
                key: (value.strip() if isinstance(value, str) else value)
                for key, value in row.items()
            }
            yield cleaned

def add_reference_path(
    references: Dict[str, List[str]], reference_id: str, reference_path: str
) -> None:
    ref_id = reference_id.strip()
    ref_path = reference_path.strip()
    if not ref_id or not ref_path:
        return
    bucket = references.setdefault(ref_id, [])
    if ref_path not in bucket:
        bucket.append(ref_path)

def load_references_from_root(
    references_root: str, base_dir: Path
) -> Dict[str, List[str]]:
    print(f"[DEBUG] Loading references from root: {references_root}")
    root = resolve_path(references_root, base_dir)
    if not root.exists():
        raise FileNotFoundError(f"references root not found: {references_root}")
    if not root.is_dir():
        raise ValueError(f"references root is not a directory: {references_root}")

    references: Dict[str, List[str]] = {}
    person_dirs = sorted((path for path in root.iterdir() if path.is_dir()), key=lambda p: p.name)
    print(f"[DEBUG] Found {len(person_dirs)} person directories")
    for idx, person_dir in enumerate(person_dirs, 1):
        person_id = person_dir.name.strip()
        if not person_id:
            continue
        references.setdefault(person_id, [])
        image_files = sorted(person_dir.rglob("*"), key=lambda p: p.as_posix())
        for image_path in image_files:
            if not image_path.is_file():
                continue
            if image_path.suffix.lower() not in IMAGE_EXTS:
                continue
            add_reference_path(references, person_id, str(image_path.resolve()))
        if idx % 100 == 0:
            print(f"[DEBUG] Processed {idx}/{len(person_dirs)} person directories")
    print(f"[DEBUG] Loaded {len(references)} references from root")
    return references

def load_references_from_manifest(
    manifest_parquet: str,
    base_dir: Path,
) -> Dict[str, List[str]]:
    path = resolve_path(manifest_parquet, base_dir)
    if not path.exists():
        raise FileNotFoundError(f"references manifest parquet not found: {manifest_parquet}")

    pf = pq.ParquetFile(str(path))
    source_columns = set(pf.schema.names)

    id_column = None
    for candidate in ("reference_id", "person_id"):
        if candidate in source_columns:
            id_column = candidate
            break

    path_column = None
    for candidate in ("reference_image_path", "image_path"):
        if candidate in source_columns:
            path_column = candidate
            break

    if id_column is None or path_column is None:
        raise ValueError(
            "references manifest parquet must contain one id column "
            "(reference_id/person_id) and one path column "
            "(reference_image_path/image_path)"
        )

    references: Dict[str, List[str]] = defaultdict(list)
    dedupe: Dict[str, set] = defaultdict(set)
    row_count = 0
    for batch in pf.iter_batches(batch_size=200_000, columns=[id_column, path_column]):
        rows = batch.to_pydict()
        ids = rows[id_column]
        paths = rows[path_column]
        for reference_id_raw, image_path_raw in zip(ids, paths):
            row_count += 1
            reference_id = clean_optional_text(str(reference_id_raw) if reference_id_raw is not None else None)
            image_path = clean_optional_text(str(image_path_raw) if image_path_raw is not None else None)
            if reference_id is None or image_path is None:
                continue
            if image_path in dedupe[reference_id]:
                continue
            dedupe[reference_id].add(image_path)
            references[reference_id].append(image_path)

    if not references:
        print(f"[warn] references manifest has no valid rows: {path}")
        return {}

    ordered: Dict[str, List[str]] = {}
    for reference_id in sorted(references.keys()):
        ordered[reference_id] = sorted(references[reference_id], key=lambda x: x.lower())

    print(
        f"[DEBUG] Loaded {len(ordered)} references from manifest "
        f"({row_count} raw rows): {path}"
    )
    return ordered

def load_references(args: argparse.Namespace, base_dir: Path) -> Dict[str, List[str]]:
    print(f"[DEBUG] Starting reference loading...")
    references: Dict[str, List[str]] = {}

    if args.references_manifest_parquet:
        print(f"[DEBUG] Loading references from manifest: {args.references_manifest_parquet}")
        references = load_references_from_manifest(args.references_manifest_parquet, base_dir)
        if args.references_csv or args.references_root or args.reference_image:
            print(
                "[warn] references-manifest-parquet is set; "
                "skip references-csv/references-root/reference-image sources"
            )
    else:
        if args.references_csv:
            print(f"[DEBUG] Loading references from CSV: {args.references_csv}")
            with open(args.references_csv, "r", encoding="utf-8-sig", newline="") as fp:
                reader = csv.DictReader(fp)
                if reader.fieldnames is None:
                    raise ValueError(f"CSV has no header: {args.references_csv}")

                id_column = None
                for candidate in ("reference_id", "person_id"):
                    if candidate in reader.fieldnames:
                        id_column = candidate
                        break

                path_column = None
                for candidate in ("reference_image_path", "image_path"):
                    if candidate in reader.fieldnames:
                        path_column = candidate
                        break

                if id_column is None or path_column is None:
                    raise ValueError(
                        "references CSV must contain one id column "
                        "(reference_id/person_id) and one path column "
                        "(reference_image_path/image_path)"
                    )

                row_count = 0
                for row in reader:
                    row_count += 1
                    reference_id = (row.get(id_column) or "").strip()
                    reference_path = (row.get(path_column) or "").strip()
                    add_reference_path(references, reference_id, reference_path)
                    if row_count % 1000 == 0:
                        print(f"[DEBUG] Processed {row_count} CSV rows")
            print(f"[DEBUG] Loaded {len(references)} references from CSV")

        if args.reference_image:
            reference_id = (args.reference_id or Path(args.reference_image).stem).strip()
            add_reference_path(references, reference_id, args.reference_image)

        if args.references_root:
            root_refs = load_references_from_root(args.references_root, base_dir)
            for reference_id, paths in root_refs.items():
                references.setdefault(reference_id, [])
                for path in paths:
                    add_reference_path(references, reference_id, path)

    if not references:
        raise ValueError("No references loaded")

    for reference_id in references:
        references[reference_id] = sorted(references[reference_id], key=lambda x: x.lower())
    return references

def load_pairs(pairs_csv: str) -> Tuple[Dict[str, List[str]], int, int]:
    print(f"[DEBUG] Loading pairs from: {pairs_csv}")
    post_to_refs: Dict[str, set] = defaultdict(set)
    seen = set()
    duplicate_count = 0

    with open(pairs_csv, "r", encoding="utf-8-sig", newline="") as fp:
        reader = csv.DictReader(fp)
        if reader.fieldnames is None:
            raise ValueError(f"CSV has no header: {pairs_csv}")

        ref_column = None
        for candidate in ("reference_id", "person_id"):
            if candidate in reader.fieldnames:
                ref_column = candidate
                break

        if ref_column is None or "post_id" not in reader.fieldnames:
            raise ValueError(
                "pairs CSV must contain post_id and one id column "
                "(reference_id/person_id)"
            )

        row_count = 0
        for row in reader:
            row_count += 1
            reference_id = (row.get(ref_column) or "").strip()
            post_id = (row.get("post_id") or "").strip()
            if not reference_id or not post_id:
                continue
            key = (reference_id, post_id)
            if key in seen:
                duplicate_count += 1
                continue
            seen.add(key)
            post_to_refs[post_id].add(reference_id)
            if row_count % 10000 == 0:
                print(f"[DEBUG] Loaded {row_count} pairs rows, {len(seen)} unique pairs")

    ordered = {post_id: sorted(list(refs)) for post_id, refs in post_to_refs.items()}
    print(f"[DEBUG] Pairs loaded: {len(seen)} unique pairs, {duplicate_count} duplicates, {len(ordered)} posts")
    return ordered, len(seen), duplicate_count

def load_post_images_from_csv(
    csv_path: str, target_post_ids: set
) -> Dict[str, List[Tuple[str, str]]]:
    post_images: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    dedupe: Dict[str, set] = defaultdict(set)
    for row in load_csv_rows(csv_path, ["post_id", "image_path"]):
        post_id = row["post_id"]
        if post_id not in target_post_ids:
            continue
        image_path = row["image_path"]
        image_id = row.get("image_id") or derive_default_image_id(image_path)
        if not image_path:
            continue
        key = (image_id, image_path)
        if key in dedupe[post_id]:
            continue
        dedupe[post_id].add(key)
        post_images[post_id].append((image_id, image_path))
    for post_id in post_images:
        post_images[post_id].sort(key=lambda x: x[0])
    return post_images

def load_post_images_from_manifest(
    manifest_parquet: str,
    base_dir: Path,
    target_post_ids: set,
) -> Dict[str, List[Tuple[str, str]]]:
    path = resolve_path(manifest_parquet, base_dir)
    if not path.exists():
        raise FileNotFoundError(f"post images manifest parquet not found: {manifest_parquet}")

    pf = pq.ParquetFile(str(path))
    source_columns = set(pf.schema.names)
    if "post_id" not in source_columns:
        raise ValueError("post images manifest parquet must contain post_id")

    path_column = None
    for candidate in ("post_image_path", "image_path"):
        if candidate in source_columns:
            path_column = candidate
            break
    if path_column is None:
        raise ValueError(
            "post images manifest parquet must contain one path column "
            "(post_image_path/image_path)"
        )

    image_id_column = "post_image_id" if "post_image_id" in source_columns else None

    requested_columns = ["post_id", path_column]
    if image_id_column is not None:
        requested_columns.append(image_id_column)

    post_images: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    dedupe: Dict[str, set] = defaultdict(set)

    row_count = 0
    for batch in pf.iter_batches(batch_size=200_000, columns=requested_columns):
        data = batch.to_pydict()
        post_ids = data["post_id"]
        image_paths = data[path_column]
        image_ids = data[image_id_column] if image_id_column is not None else [None] * len(post_ids)

        for post_id_raw, image_path_raw, image_id_raw in zip(post_ids, image_paths, image_ids):
            row_count += 1
            post_id = clean_optional_text(str(post_id_raw) if post_id_raw is not None else None)
            image_path = clean_optional_text(str(image_path_raw) if image_path_raw is not None else None)
            if post_id is None or image_path is None:
                continue
            if post_id not in target_post_ids:
                continue

            image_id = clean_optional_text(str(image_id_raw) if image_id_raw is not None else None)
            if image_id is None:
                image_id = derive_default_image_id(image_path)

            key = (image_id, image_path)
            if key in dedupe[post_id]:
                continue
            dedupe[post_id].add(key)
            post_images[post_id].append((image_id, image_path))

    for post_id in post_images:
        post_images[post_id].sort(key=lambda x: x[0])

    print(
        f"[DEBUG] Loaded post images from manifest: posts={len(post_images)}, "
        f"rows={row_count}, manifest={path}"
    )
    return post_images

def load_post_images_from_root(
    posts_root: str, target_post_ids: set
) -> Dict[str, List[Tuple[str, str]]]:
    root = Path(posts_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"posts root not found: {posts_root}")

    post_images: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    for file_path in root.rglob("*"):
        if not file_path.is_file():
            continue
        if file_path.suffix.lower() not in IMAGE_EXTS:
            continue
        rel = file_path.relative_to(root)
        if len(rel.parts) < 2:
            continue
        post_id = rel.parts[0]
        if post_id not in target_post_ids:
            continue
        image_id = rel.as_posix()
        post_images[post_id].append((image_id, str(file_path)))
    for post_id in post_images:
        post_images[post_id].sort(key=lambda x: x[0])
    return post_images

def build_image_tasks(
    post_to_refs: Dict[str, List[str]],
    post_images: Dict[str, List[Tuple[str, str]]],
) -> List[ImageTask]:
    tasks: List[ImageTask] = []
    seen_task_keys: Dict[str, str] = {}
    duplicate_examples: List[Tuple[str, str, str]] = []

    for post_id in sorted(post_to_refs.keys()):
        for image_id, image_path in post_images.get(post_id, []):
            task = ImageTask(post_id=post_id, image_id=image_id, image_path=image_path)
            existing_path = seen_task_keys.get(task.task_key)
            if existing_path is not None and existing_path != image_path:
                if len(duplicate_examples) < 10:
                    duplicate_examples.append((task.task_key, existing_path, image_path))
                continue
            seen_task_keys[task.task_key] = image_path
            tasks.append(task)

    if duplicate_examples:
        sample = "; ".join(
            f"{task_key} -> [{old_path}] vs [{new_path}]"
            for task_key, old_path, new_path in duplicate_examples
        )
        raise ValueError(
            "Duplicate post_id::image_id keys found with different image_path values. "
            "Please ensure image_id is unique per post. "
            f"Examples: {sample}"
        )

    return tasks

def iter_prefetched_images(
    tasks: Sequence[ImageTask],
    resolve_source: Callable[[ImageTask], str],
    load_image: Callable[[str], Optional[np.ndarray]],
    workers: int,
    inflight: int,
    consume_mode: str = "fifo",
) -> Iterator[Tuple[ImageTask, str, Optional[np.ndarray], Optional[str]]]:
    if not tasks:
        return

    def submit_task(
        executor: ThreadPoolExecutor,
        task: ImageTask,
    ) -> Tuple[ImageTask, str, Future]:
        source = resolve_source(task)
        future = executor.submit(load_image, source)
        return task, source, future

    if workers <= 1 or inflight <= 1:
        for task in tasks:
            source = resolve_source(task)
            try:
                image = load_image(source)
                read_error = None
            except Exception as exc:
                image = None
                read_error = str(exc)
            yield task, source, image, read_error
        return

    task_iter = iter(tasks)
    max_inflight = max(1, inflight)
    consume_mode_normalized = (consume_mode or "fifo").strip().lower()
    with ThreadPoolExecutor(max_workers=max(1, workers)) as executor:
        if consume_mode_normalized == "as-completed":
            future_map: Dict[Future, Tuple[ImageTask, str]] = {}

            while len(future_map) < max_inflight:
                try:
                    task, source, future = submit_task(executor, next(task_iter))
                except StopIteration:
                    break
                future_map[future] = (task, source)

            while future_map:
                completed_future = None
                for future in as_completed(list(future_map.keys())):
                    completed_future = future
                    break
                if completed_future is None:
                    break

                task, source = future_map.pop(completed_future)
                try:
                    image = completed_future.result()
                    read_error = None
                except Exception as exc:
                    image = None
                    read_error = str(exc)
                yield task, source, image, read_error

                try:
                    next_task, next_source, next_future = submit_task(executor, next(task_iter))
                    future_map[next_future] = (next_task, next_source)
                except StopIteration:
                    pass
        else:
            queue: deque[Tuple[ImageTask, str, Future]] = deque()

            while len(queue) < max_inflight:
                try:
                    queue.append(submit_task(executor, next(task_iter)))
                except StopIteration:
                    break

            while queue:
                task, source, future = queue.popleft()
                try:
                    image = future.result()
                    read_error = None
                except Exception as exc:
                    image = None
                    read_error = str(exc)
                yield task, source, image, read_error
                try:
                    queue.append(submit_task(executor, next(task_iter)))
                except StopIteration:
                    pass

# -----------------------------------------------------------------------------
# 检测与特征提取
# -----------------------------------------------------------------------------

def bbox_iou(b1: np.ndarray, b2: np.ndarray) -> float:
    x1 = max(float(b1[0]), float(b2[0]))
    y1 = max(float(b1[1]), float(b2[1]))
    x2 = min(float(b1[2]), float(b2[2]))
    y2 = min(float(b1[3]), float(b2[3]))
    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter = inter_w * inter_h
    area1 = max(0.0, float(b1[2] - b1[0])) * max(0.0, float(b1[3] - b1[1]))
    area2 = max(0.0, float(b2[2] - b2[0])) * max(0.0, float(b2[3] - b2[1]))
    denom = area1 + area2 - inter
    if denom <= 0:
        return 0.0
    return inter / denom

def normalize_bbox(
    bbox: np.ndarray, width: int, height: int
) -> Tuple[float, float, float, float]:
    x1 = float(np.clip(bbox[0] / max(width, 1), 0.0, 1.0))
    y1 = float(np.clip(bbox[1] / max(height, 1), 0.0, 1.0))
    x2 = float(np.clip(bbox[2] / max(width, 1), 0.0, 1.0))
    y2 = float(np.clip(bbox[3] / max(height, 1), 0.0, 1.0))
    return x1, y1, x2, y2

def decision_from_similarity(
    similarity: float, match_threshold: float, suspect_threshold: float
) -> str:
    if similarity >= match_threshold:
        return "MATCH"
    if similarity >= suspect_threshold:
        return "MAYBE"
    return "NO_MATCH"

def build_detect_passes(
    det_sizes: Sequence[Tuple[int, int]],
    det_thresh: float,
    det_thresh_fallback: float,
    enable_flip: bool,
) -> List[DetectPass]:
    passes: List[DetectPass] = []
    base_size = det_sizes[0]
    passes.append(DetectPass("base", base_size, det_thresh, False))

    if det_thresh_fallback < det_thresh:
        passes.append(DetectPass("base_low", base_size, det_thresh_fallback, False))

    for idx, det_size in enumerate(det_sizes[1:], 1):
        passes.append(
            DetectPass(f"scale_{idx}", det_size, det_thresh_fallback, False)
        )

    if enable_flip:
        extra = [
            DetectPass(f"{p.name}_flip", p.input_size, p.det_thresh, True)
            for p in passes
        ]
        passes.extend(extra)

    return passes

def detect_faces_in_pass(
    app: FaceAnalysis,
    image_bgr: np.ndarray,
    detect_pass: DetectPass,
    max_faces_per_image: int,
) -> List[Face]:
    det_model = app.det_model
    original_thresh = float(det_model.det_thresh)
    width = image_bgr.shape[1]
    work_img = cv2.flip(image_bgr, 1) if detect_pass.flip else image_bgr

    try:
        det_model.det_thresh = detect_pass.det_thresh
        bboxes, kpss = det_model.detect(
            work_img,
            input_size=detect_pass.input_size,
            max_num=max_faces_per_image,
            metric="default",
        )
    finally:
        det_model.det_thresh = original_thresh

    if bboxes is None or bboxes.shape[0] == 0:
        return []

    faces: List[Face] = []
    for idx in range(bboxes.shape[0]):
        bbox = bboxes[idx, 0:4].astype(np.float32)
        score = float(bboxes[idx, 4])
        kps = None
        if kpss is not None:
            kps = kpss[idx].astype(np.float32)

        if detect_pass.flip:
            bbox = np.array(
                [width - bbox[2], bbox[1], width - bbox[0], bbox[3]],
                dtype=np.float32,
            )
            if kps is not None:
                kps[:, 0] = width - kps[:, 0]

        face = Face(bbox=bbox, det_score=score, kps=kps)
        face.detect_pass = detect_pass.name
        face.detect_size = f"{detect_pass.input_size[0]}x{detect_pass.input_size[1]}"
        face.detect_flip = bool(detect_pass.flip)
        faces.append(face)
    return faces

def dedupe_faces_by_iou(faces: Sequence[Face], iou_threshold: float) -> List[Face]:
    ordered = sorted(
        faces, key=lambda f: float(getattr(f, "det_score", 0.0) or 0.0), reverse=True
    )
    kept: List[Face] = []
    for face in ordered:
        bbox = getattr(face, "bbox", None)
        if bbox is None:
            continue
        overlap = False
        for kept_face in kept:
            kept_bbox = getattr(kept_face, "bbox", None)
            if kept_bbox is None:
                continue
            if bbox_iou(bbox, kept_bbox) >= iou_threshold:
                overlap = True
                break
        if overlap:
            continue
        kept.append(face)
    return kept

def filter_faces_by_geometry(
    faces: Sequence[Face],
    image_shape: Tuple[int, int, int],
    min_face_area_ratio: float,
    max_bbox_aspect: float,
) -> List[Face]:
    height, width = image_shape[:2]
    valid: List[Face] = []
    for face in faces:
        bbox = getattr(face, "bbox", None)
        if bbox is None or len(bbox) < 4:
            continue
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        if bw <= 0 or bh <= 0:
            continue
        area_ratio = (bw * bh) / float(max(width * height, 1))
        aspect = max(bw / bh, bh / bw)
        if area_ratio < min_face_area_ratio:
            continue
        if aspect > max_bbox_aspect:
            continue
        face.bbox_area_ratio = float(area_ratio)
        valid.append(face)
    return valid

def attach_embeddings(app: FaceAnalysis, image_bgr: np.ndarray, faces: Sequence[Face]) -> None:
    for face in faces:
        for task_name, model in app.models.items():
            if task_name == "detection":
                continue
            model.get(image_bgr, face)

def detect_faces_with_strategy(
    app: FaceAnalysis,
    image_bgr: np.ndarray,
    detect_passes: Sequence[DetectPass],
    detect_mode: str,
    max_faces_per_image: int,
    dedupe_iou: float,
    min_face_area_ratio: float,
    max_bbox_aspect: float,
) -> List[Face]:
    raw_faces: List[Face] = []

    if detect_mode == "fast":
        first_batch = detect_faces_in_pass(
            app, image_bgr, detect_passes[0], max_faces_per_image
        )
        raw_faces.extend(first_batch)
        if not first_batch:
            for detect_pass in detect_passes[1:]:
                raw_faces.extend(
                    detect_faces_in_pass(app, image_bgr, detect_pass, max_faces_per_image)
                )
    else:
        for detect_pass in detect_passes:
            raw_faces.extend(
                detect_faces_in_pass(app, image_bgr, detect_pass, max_faces_per_image)
            )

    if not raw_faces:
        return []

    deduped = dedupe_faces_by_iou(raw_faces, dedupe_iou)
    filtered = filter_faces_by_geometry(
        deduped, image_bgr.shape, min_face_area_ratio, max_bbox_aspect
    )
    if not filtered:
        return []

    attach_embeddings(app, image_bgr, filtered)
    return filtered

def detect_reference_faces_with_fallback(
    app: FaceAnalysis,
    image_bgr: np.ndarray,
    detect_passes: Sequence[DetectPass],
    args: argparse.Namespace,
) -> List[Face]:
    faces = detect_faces_with_strategy(
        app=app,
        image_bgr=image_bgr,
        detect_passes=detect_passes,
        detect_mode=args.det_mode,
        max_faces_per_image=args.max_faces_per_image,
        dedupe_iou=args.dedupe_iou,
        min_face_area_ratio=args.min_face_area_ratio,
        max_bbox_aspect=args.max_bbox_aspect,
    )
    if faces:
        return faces

    seen_sizes = set()
    ref_low_passes: List[DetectPass] = []
    for detect_pass in detect_passes:
        if detect_pass.input_size in seen_sizes:
            continue
        seen_sizes.add(detect_pass.input_size)
        ref_low_passes.append(
            DetectPass(
                name=f"ref_low_{detect_pass.input_size[0]}x{detect_pass.input_size[1]}",
                input_size=detect_pass.input_size,
                det_thresh=args.reference_det_thresh,
                flip=False,
            )
        )
    if not ref_low_passes:
        ref_low_passes.append(
            DetectPass(
                name="ref_low_640x640",
                input_size=(640, 640),
                det_thresh=args.reference_det_thresh,
                flip=False,
            )
        )

    faces = detect_faces_with_strategy(
        app=app,
        image_bgr=image_bgr,
        detect_passes=ref_low_passes,
        detect_mode="recall",
        max_faces_per_image=args.max_faces_per_image,
        dedupe_iou=args.dedupe_iou,
        min_face_area_ratio=args.min_face_area_ratio,
        max_bbox_aspect=args.max_bbox_aspect,
    )
    if faces:
        return faces

    height, width = image_bgr.shape[:2]
    if min(height, width) > args.reference_small_side_threshold:
        return []

    for ratio in args.reference_pad_ratios:
        pad = int(max(height, width) * ratio)
        if pad <= 0:
            continue
        padded = cv2.copyMakeBorder(
            image_bgr,
            pad,
            pad,
            pad,
            pad,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        faces = detect_faces_with_strategy(
            app=app,
            image_bgr=padded,
            detect_passes=ref_low_passes,
            detect_mode="recall",
            max_faces_per_image=args.max_faces_per_image,
            dedupe_iou=args.dedupe_iou,
            min_face_area_ratio=args.min_face_area_ratio,
            max_bbox_aspect=args.max_bbox_aspect,
        )
        if faces:
            for face in faces:
                old_name = getattr(face, "detect_pass", "unknown")
                face.detect_pass = f"ref_pad_{ratio:.2f}:{old_name}"
            return faces
    return []

def init_model(
    model_pack: str,
    model_root: str,
    first_det_size: Tuple[int, int],
    det_thresh: float,
    cuda_device_id: Optional[int] = None,
    allow_cpu_fallback: bool = True,
) -> FaceAnalysis:
    available = ort.get_available_providers()
    use_cuda = cuda_device_id is not None and "CUDAExecutionProvider" in available

    if use_cuda:
        device_id = int(cuda_device_id if cuda_device_id is not None else 0)
        providers: List[Any] = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": str(device_id),
                },
            )
        ]
        if allow_cpu_fallback:
            providers.append("CPUExecutionProvider")
        ctx_id = device_id
    else:
        if "CPUExecutionProvider" not in available:
            raise RuntimeError("CPUExecutionProvider is not available")
        providers = ["CPUExecutionProvider"]
        ctx_id = -1

    app = FaceAnalysis(
        name=model_pack,
        root=model_root,
        providers=providers,
        allowed_modules=["detection", "recognition"],
    )
    app.prepare(ctx_id=ctx_id, det_size=first_det_size, det_thresh=det_thresh)
    return app

def get_active_providers(app: FaceAnalysis) -> List[str]:
    try:
        session = app.det_model.session
        providers = session.get_providers()
        return [str(item) for item in providers]
    except Exception:
        return []

def compute_pose_features(
    keypoints: Optional[np.ndarray],
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[str]]:
    if keypoints is None:
        return None, None, None, None
    kps = np.asarray(keypoints, dtype=np.float32)
    if kps.ndim != 2 or kps.shape[0] < 5 or kps.shape[1] < 2:
        return None, None, None, None

    left_eye = kps[0]
    right_eye = kps[1]
    nose = kps[2]
    mouth_left = kps[3]
    mouth_right = kps[4]

    eye_dx = float(right_eye[0] - left_eye[0])
    eye_dy = float(right_eye[1] - left_eye[1])
    roll_deg = float(np.degrees(np.arctan2(eye_dy, eye_dx)))

    eye_mid = (left_eye + right_eye) / 2.0
    mouth_mid = (mouth_left + mouth_right) / 2.0

    eye_distance = max(float(np.linalg.norm(right_eye - left_eye)), 1e-6)
    vertical_span = max(float(mouth_mid[1] - eye_mid[1]), 1e-6)

    yaw_proxy = float((nose[0] - eye_mid[0]) / eye_distance)
    pitch_proxy = float((nose[1] - ((eye_mid[1] + mouth_mid[1]) / 2.0)) / vertical_span)

    abs_yaw = abs(yaw_proxy)
    if abs_yaw <= 0.20:
        pose_bucket = "FRONTAL"
    elif abs_yaw <= 0.50:
        pose_bucket = "HALF_PROFILE"
    else:
        pose_bucket = "PROFILE"
    return roll_deg, yaw_proxy, pitch_proxy, pose_bucket

# -----------------------------------------------------------------------------
# Parquet Schema 与写入器
# -----------------------------------------------------------------------------

def get_result_schema() -> pa_types.Schema:
    if pa is None:
        raise RuntimeError("pyarrow not installed. Please run: pip install pyarrow")
    return pa.schema(
        [
            pa.field("run_id", pa.string()),
            pa.field("run_utc", pa.string()),
            pa.field("run_mode", pa.string()),
            pa.field("run_date", pa.string()),
            pa.field("task_key", pa.string()),
            pa.field("model_pack", pa.string()),
            pa.field("reference_id", pa.string()),
            pa.field("reference_image_path", pa.string()),
            pa.field("reference_status", pa.string()),
            pa.field("reference_det_score", pa.float32()),
            pa.field("reference_image_count", pa.int32()),
            pa.field("reference_valid_count", pa.int32()),
            pa.field("post_id", pa.string()),
            pa.field("post_bucket", pa.int32()),
            pa.field("pair_id", pa.string()),
            pa.field("post_image_id", pa.string()),
            pa.field("post_image_path", pa.string()),
            pa.field("image_width", pa.int32()),
            pa.field("image_height", pa.int32()),
            pa.field("det_face_count", pa.int32()),
            pa.field("selected_face_index", pa.int32()),
            pa.field("detect_pass", pa.string()),
            pa.field("detect_size", pa.string()),
            pa.field("detect_flip", pa.bool_()),
            pa.field("det_score", pa.float32()),
            pa.field("bbox_x1", pa.float32()),
            pa.field("bbox_y1", pa.float32()),
            pa.field("bbox_x2", pa.float32()),
            pa.field("bbox_y2", pa.float32()),
            pa.field("bbox_x1_norm", pa.float32()),
            pa.field("bbox_y1_norm", pa.float32()),
            pa.field("bbox_x2_norm", pa.float32()),
            pa.field("bbox_y2_norm", pa.float32()),
            pa.field("similarity", pa.float32()),
            pa.field("similarity_agg_mode", pa.string()),
            pa.field("best_reference_image_path", pa.string()),
            pa.field("best_reference_det_score", pa.float32()),
            pa.field("pose_roll_deg", pa.float32()),
            pa.field("pose_yaw_proxy", pa.float32()),
            pa.field("pose_pitch_proxy", pa.float32()),
            pa.field("pose_bucket", pa.string()),
            pa.field("decision", pa.string()),
            pa.field("match_threshold", pa.float32()),
            pa.field("suspect_threshold", pa.float32()),
            pa.field("det_thresh", pa.float32()),
            pa.field("det_thresh_fallback", pa.float32()),
            pa.field("error_code", pa.string()),
            pa.field("error_message", pa.string()),
        ]
    )

def get_cache_schema() -> pa_types.Schema:
    if pa is None:
        raise RuntimeError("pyarrow not installed. Please run: pip install pyarrow")
    return pa.schema(
        [
            pa.field("run_id", pa.string()),
            pa.field("run_utc", pa.string()),
            pa.field("run_mode", pa.string()),
            pa.field("run_date", pa.string()),
            pa.field("task_key", pa.string()),
            pa.field("post_id", pa.string()),
            pa.field("post_bucket", pa.int32()),
            pa.field("post_image_id", pa.string()),
            pa.field("post_image_path", pa.string()),
            pa.field("image_width", pa.int32()),
            pa.field("image_height", pa.int32()),
            pa.field("row_type", pa.string()),
            pa.field("image_status", pa.string()),
            pa.field("det_face_count", pa.int32()),
            pa.field("selected_face_index", pa.int32()),
            pa.field("detect_pass", pa.string()),
            pa.field("detect_size", pa.string()),
            pa.field("detect_flip", pa.bool_()),
            pa.field("det_score", pa.float32()),
            pa.field("bbox_x1", pa.float32()),
            pa.field("bbox_y1", pa.float32()),
            pa.field("bbox_x2", pa.float32()),
            pa.field("bbox_y2", pa.float32()),
            pa.field("bbox_x1_norm", pa.float32()),
            pa.field("bbox_y1_norm", pa.float32()),
            pa.field("bbox_x2_norm", pa.float32()),
            pa.field("bbox_y2_norm", pa.float32()),
            pa.field("embedding", pa.list_(pa.float32())),
            pa.field("pose_roll_deg", pa.float32()),
            pa.field("pose_yaw_proxy", pa.float32()),
            pa.field("pose_pitch_proxy", pa.float32()),
            pa.field("pose_bucket", pa.string()),
            pa.field("error_code", pa.string()),
            pa.field("error_message", pa.string()),
        ]
    )

def get_cache_detection_summary_schema() -> pa_types.Schema:
    cache_schema = get_cache_schema()
    fields = [field for field in cache_schema if field.name != "embedding"]
    return pa.schema(fields)

class RollingParquetSink:
    def __init__(
        self,
        output_dir: Path,
        file_prefix: str,
        schema: pa_types.Schema,
        flush_rows: int,
        max_rows_per_file: int,
        max_file_mb: int,
        row_group_size: int,
        compression: str,
    ) -> None:
        if pa is None or pq is None:
            raise RuntimeError("pyarrow not installed. Please run: pip install pyarrow")

        self.output_dir = output_dir
        self.file_prefix = file_prefix
        self.schema = schema
        self.flush_rows = max(1, flush_rows)
        self.max_rows_per_file = max(1, max_rows_per_file)
        self.max_file_bytes = max(1, max_file_mb) * 1024 * 1024
        self.row_group_size = max(1, row_group_size)
        self.compression = compression

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self._field_names = [field.name for field in self.schema]
        self._buffer: List[dict] = []
        self._writer = None
        self._tmp_path: Optional[Path] = None
        self._final_path: Optional[Path] = None
        self._part_index = self._discover_next_part_index()
        self._current_rows = 0
        self._current_bytes = 0
        self._files: List[str] = []

    def _discover_next_part_index(self) -> int:
        max_index = 0
        prefix = f"{self.file_prefix}_part_"
        suffix = ".parquet"
        for path in self.output_dir.glob(f"{self.file_prefix}_part_*.parquet"):
            if not path.is_file():
                continue
            name = path.name
            if not name.startswith(prefix) or not name.endswith(suffix):
                continue
            part_text = name[len(prefix) : -len(suffix)]
            if not part_text.isdigit():
                continue
            part_index = int(part_text)
            if part_index > max_index:
                max_index = part_index
        return max_index + 1

    def _normalize_row(self, row: dict) -> dict:
        return {name: row.get(name) for name in self._field_names}

    def write_row(self, row: dict) -> None:
        self._buffer.append(self._normalize_row(row))
        if len(self._buffer) >= self.flush_rows:
            self.flush()

    def write_rows(self, rows: Sequence[dict]) -> None:
        for row in rows:
            self.write_row(row)

    def _open_writer(self) -> None:
        if self._writer is not None:
            return
        file_name = f"{self.file_prefix}_part_{self._part_index:06d}.parquet"
        final_path = self.output_dir / file_name
        tmp_path = self.output_dir / f"{file_name}.tmp"
        self._tmp_path = tmp_path
        self._final_path = final_path
        self._writer = pq.ParquetWriter(
            str(tmp_path),
            self.schema,
            compression=self.compression,
        )
        self._current_rows = 0
        self._current_bytes = 0

    def _should_rotate(self) -> bool:
        if self._writer is None:
            return False
        if self._current_rows >= self.max_rows_per_file:
            return True
        if self._current_bytes >= self.max_file_bytes:
            return True
        return False

    def _finalize_writer(self) -> None:
        if self._writer is None:
            return

        self._writer.close()
        self._writer = None

        if self._tmp_path is None or self._final_path is None:
            raise RuntimeError("Invalid sink state while finalizing writer")

        os.replace(str(self._tmp_path), str(self._final_path))
        self._files.append(self._final_path.name)

        self._tmp_path = None
        self._final_path = None
        self._part_index += 1
        self._current_rows = 0
        self._current_bytes = 0

    def flush(self) -> None:
        if not self._buffer:
            return
        table = pa.Table.from_pylist(self._buffer, schema=self.schema)
        self._open_writer()
        self._writer.write_table(table, row_group_size=self.row_group_size)
        self._current_rows += len(self._buffer)
        self._current_bytes += int(table.nbytes)
        self._buffer.clear()
        if self._should_rotate():
            self._finalize_writer()

    def _write_manifest(self) -> None:
        files_on_disk = sorted(
            path.name
            for path in self.output_dir.glob("*.parquet")
            if path.is_file() and not path.name.endswith(".tmp")
        )
        manifest = {
            "created_utc": now_utc_iso(),
            "files": files_on_disk,
            "file_count": len(files_on_disk),
        }
        path = self.output_dir / "_manifest.json"
        with open(path, "w", encoding="utf-8") as fp:
            json.dump(manifest, fp, ensure_ascii=False, indent=2)

    def close(self) -> None:
        self.flush()
        self._finalize_writer()
        self._write_manifest()

class PartitionedRollingParquetSink:
    def __init__(
        self,
        base_dir: Path,
        file_prefix: str,
        schema: pa_types.Schema,
        flush_rows: int,
        max_rows_per_file: int,
        max_file_mb: int,
        row_group_size: int,
        compression: str,
        max_open_partitions: int,
    ) -> None:
        self.base_dir = base_dir
        self.file_prefix = file_prefix
        self.schema = schema
        self.flush_rows = flush_rows
        self.max_rows_per_file = max_rows_per_file
        self.max_file_mb = max_file_mb
        self.row_group_size = row_group_size
        self.compression = compression
        self.max_open_partitions = max(1, max_open_partitions)

        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._sinks: "OrderedDict[str, RollingParquetSink]" = OrderedDict()

    def _open_sink(self, partition_key: str) -> RollingParquetSink:
        sink = self._sinks.get(partition_key)
        if sink is not None:
            self._sinks.move_to_end(partition_key)
            return sink

        if len(self._sinks) >= self.max_open_partitions:
            old_key, old_sink = self._sinks.popitem(last=False)
            old_sink.close()
            del old_key

        partition_dir = self.base_dir / partition_key
        sink = RollingParquetSink(
            output_dir=partition_dir,
            file_prefix=self.file_prefix,
            schema=self.schema,
            flush_rows=self.flush_rows,
            max_rows_per_file=self.max_rows_per_file,
            max_file_mb=self.max_file_mb,
            row_group_size=self.row_group_size,
            compression=self.compression,
        )
        self._sinks[partition_key] = sink
        return sink

    def write_row(self, row: dict, partition_key: str) -> None:
        sink = self._open_sink(partition_key)
        sink.write_row(row)

    def close(self) -> None:
        for sink in self._sinks.values():
            sink.close()
        self._sinks.clear()

# -----------------------------------------------------------------------------
# SQLite 状态管理
# -----------------------------------------------------------------------------

class SQLiteStateStore:
    def __init__(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), timeout=30.0, isolation_level=None)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA temp_store=MEMORY")
        self.conn.execute("PRAGMA busy_timeout=5000")
        self._init_schema()

    def _init_schema(self) -> None:
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS task_state (
                stage TEXT NOT NULL,
                task_key TEXT NOT NULL,
                status TEXT NOT NULL,
                attempts INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL,
                error_code TEXT,
                error_message TEXT,
                PRIMARY KEY (stage, task_key)
            )
            """
        )
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS run_meta (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )

    def reset(self) -> None:
        self.conn.execute("DELETE FROM task_state")
        self.conn.execute("DELETE FROM run_meta")

    def reset_stage(self, stage: str) -> int:
        cur = self.conn.execute(
            "DELETE FROM task_state WHERE stage = ?",
            (stage,),
        )
        return int(cur.rowcount or 0)

    def get_meta(self, key: str) -> Optional[str]:
        row = self.conn.execute(
            "SELECT value FROM run_meta WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            return None
        return str(row[0])

    def set_meta(self, key: str, value: str) -> None:
        self.conn.execute(
            "REPLACE INTO run_meta(key, value) VALUES (?, ?)",
            (key, value),
        )

    def task_status(self, stage: str, task_key: str) -> Optional[str]:
        row = self.conn.execute(
            "SELECT status FROM task_state WHERE stage = ? AND task_key = ?",
            (stage, task_key),
        ).fetchone()
        if row is None:
            return None
        return str(row[0])

    def recover_stale_running(self, stage: str, stale_seconds: int) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(seconds=stale_seconds)).isoformat()
        cur = self.conn.execute(
            """
            UPDATE task_state
               SET status = 'pending', updated_at = ?
             WHERE stage = ? AND status = 'running' AND updated_at < ?
            """,
            (now_utc_iso(), stage, cutoff),
        )
        return int(cur.rowcount or 0)

    def claim_task(self, stage: str, task_key: str, max_retries: int) -> bool:
        with self.conn:
            row = self.conn.execute(
                "SELECT status, attempts FROM task_state WHERE stage = ? AND task_key = ?",
                (stage, task_key),
            ).fetchone()

            now_text = now_utc_iso()
            if row is None:
                self.conn.execute(
                    """
                    INSERT INTO task_state(stage, task_key, status, attempts, updated_at)
                    VALUES (?, ?, 'running', 1, ?)
                    """,
                    (stage, task_key, now_text),
                )
                return True

            status = str(row[0])
            attempts = int(row[1])

            if status == "done":
                return False
            if status == "running":
                return False
            if status == "failed" and attempts >= max_retries:
                return False

            self.conn.execute(
                """
                UPDATE task_state
                   SET status = 'running',
                       attempts = ?,
                       updated_at = ?,
                       error_code = NULL,
                       error_message = NULL
                 WHERE stage = ? AND task_key = ?
                """,
                (attempts + 1, now_text, stage, task_key),
            )
            return True

    def mark_done(self, stage: str, task_key: str) -> None:
        self.conn.execute(
            """
            UPDATE task_state
               SET status = 'done', updated_at = ?, error_code = NULL, error_message = NULL
             WHERE stage = ? AND task_key = ?
            """,
            (now_utc_iso(), stage, task_key),
        )

    def mark_failed(
        self,
        stage: str,
        task_key: str,
        error_code: str,
        error_message: str,
    ) -> None:
        self.conn.execute(
            """
            UPDATE task_state
               SET status = 'failed', updated_at = ?, error_code = ?, error_message = ?
             WHERE stage = ? AND task_key = ?
            """,
            (now_utc_iso(), error_code, error_message[:2000], stage, task_key),
        )

    def stage_counts(self, stage: str) -> Dict[str, int]:
        rows = self.conn.execute(
            "SELECT status, COUNT(*) FROM task_state WHERE stage = ? GROUP BY status",
            (stage,),
        ).fetchall()
        result: Dict[str, int] = {}
        for status, count in rows:
            result[str(status)] = int(count)
        return result

    def stage_total(self, stage: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) FROM task_state WHERE stage = ?",
            (stage,),
        ).fetchone()
        return int(row[0]) if row is not None else 0

    def close(self) -> None:
        self.conn.close()

# -----------------------------------------------------------------------------
# 参考图特征准备
# -----------------------------------------------------------------------------

def load_reference_embeddings(
    app: FaceAnalysis,
    references: Dict[str, List[str]],
    base_dir: Path,
    detect_passes: Sequence[DetectPass],
    args: argparse.Namespace,
    reference_cache: Optional[ReferenceEmbeddingCache] = None,
) -> Dict[str, ReferenceInfo]:
    result: Dict[str, ReferenceInfo] = {}
    total_refs = len(references)
    print(f"[DEBUG] Loading {total_refs} reference embeddings...")

    for ref_idx, (reference_id, raw_paths) in enumerate(sorted(references.items()), 1):
        if ref_idx % 100 == 0:
            print(f"[DEBUG] Processing reference {ref_idx}/{total_refs}: {reference_id}")
        info = build_reference_info_with_app(
            app=app,
            reference_id=reference_id,
            raw_paths=raw_paths,
            base_dir=base_dir,
            detect_passes=detect_passes,
            args=args,
            reference_cache=reference_cache,
        )
        result[reference_id] = info

    ok_count = sum(1 for item in result.values() if item.status == "OK")
    error_count = total_refs - ok_count
    print(f"[DEBUG] Reference loading complete: {ok_count}/{total_refs} OK, {error_count} errors")
    return result

def build_reference_info_with_app(
    app: FaceAnalysis,
    reference_id: str,
    raw_paths: Sequence[str],
    base_dir: Path,
    detect_passes: Sequence[DetectPass],
    args: argparse.Namespace,
    reference_cache: Optional[ReferenceEmbeddingCache] = None,
) -> ReferenceInfo:
    resolved_paths = [str(resolve_path(path_text, base_dir)) for path_text in raw_paths]
    info = ReferenceInfo(
        reference_id=reference_id,
        raw_paths=list(raw_paths),
        resolved_paths=resolved_paths,
        valid_image_paths=[],
        valid_det_scores=[],
        embedding_matrix=None,
        embedding_norms=None,
        status="ERROR",
        error_message="",
    )

    embeddings: List[np.ndarray] = []
    read_error_count = 0
    no_face_count = 0
    no_embedding_count = 0

    for resolved in resolved_paths:
        if reference_cache is not None:
            cached = reference_cache.load(reference_id, resolved)
            if cached is not None:
                cached_embedding, cached_det_score = cached
                embeddings.append(cached_embedding.astype(np.float32))
                info.valid_image_paths.append(resolved)
                info.valid_det_scores.append(float(cached_det_score))
                continue

        image = cv2.imread(resolved)
        if image is None:
            read_error_count += 1
            continue

        faces = detect_reference_faces_with_fallback(
            app=app,
            image_bgr=image,
            detect_passes=detect_passes,
            args=args,
        )
        if not faces:
            no_face_count += 1
            continue

        best_face = max(
            faces,
            key=lambda face: float(getattr(face, "det_score", 0.0) or 0.0),
        )
        embedding = getattr(best_face, "embedding", None)
        if embedding is None:
            no_embedding_count += 1
            continue

        embeddings.append(embedding.astype(np.float32))
        info.valid_image_paths.append(resolved)
        det_score = float(getattr(best_face, "det_score", 0.0) or 0.0)
        info.valid_det_scores.append(det_score)

        if reference_cache is not None:
            reference_cache.save(
                reference_id=reference_id,
                image_path=resolved,
                embedding=embedding,
                det_score=det_score,
            )

    total_images = len(resolved_paths)
    if embeddings:
        matrix = np.stack(embeddings, axis=0).astype(np.float32)
        info.embedding_matrix = matrix
        info.embedding_norms = np.linalg.norm(matrix, axis=1).astype(np.float32)
        info.status = "OK"
    elif total_images == 0:
        info.status = "NO_REFERENCE_IMAGES"
        info.error_message = "no reference images found for this reference_id"
    else:
        info.status = "REFERENCE_INVALID"
        info.error_message = (
            "no valid embedding from reference images "
            f"(total={total_images}, read_error={read_error_count}, "
            f"no_face={no_face_count}, no_embedding={no_embedding_count})"
        )
        if read_error_count == total_images:
            info.status = "IMAGE_READ_ERROR"
        elif read_error_count + no_face_count == total_images:
            info.status = "NO_FACE"
        elif read_error_count + no_face_count + no_embedding_count == total_images:
            info.status = "NO_EMBEDDING"

    return info

def run_reference_embed_stage(
    args: argparse.Namespace,
    references: Dict[str, List[str]],
    base_dir: Path,
    detect_passes: Sequence[DetectPass],
    reference_cache: Optional[ReferenceEmbeddingCache],
) -> Tuple[Dict[str, ReferenceInfo], dict]:
    total_refs = len(references)
    total_images = sum(len(paths) for paths in references.values())

    stats = {
        "references_total": total_refs,
        "references_processed": 0,
        "references_ok": 0,
        "references_failed": 0,
        "reference_images_total": total_images,
        "reference_images_scanned": 0,
        "reference_images_ready": 0,
        "worker_count": 0,
        "worker_init_failures": 0,
        "providers_available": [],
        "gpu_requested": list(args.gpu_device_ids_list),
        "gpu_usable": [],
        "gpu_skipped": [],
        "gpu_worker_assignments": {},
        "gpu_worker_processed_refs": {},
        "gpu_worker_processed_images": {},
        "status_counts": defaultdict(int),
    }

    if total_refs <= 0:
        stats["elapsed_seconds"] = 0.0
        stats["references_per_second"] = 0.0
        stats["images_per_second"] = 0.0
        stats["status_counts"] = {}
        return {}, stats

    available = [str(item) for item in ort.get_available_providers()]
    stats["providers_available"] = available
    cuda_available = "CUDAExecutionProvider" in available
    requested_devices = list(dict.fromkeys(args.gpu_device_ids_list))

    worker_devices: List[Optional[int]] = []
    skipped_devices: List[str] = []
    if cuda_available and requested_devices:
        for device_id in requested_devices:
            try:
                probe_app = init_model(
                    model_pack=args.model_pack,
                    model_root=args.model_root,
                    first_det_size=detect_passes[0].input_size,
                    det_thresh=args.det_thresh,
                    cuda_device_id=int(device_id),
                    allow_cpu_fallback=False,
                )
                active_providers = get_active_providers(probe_app)
                if "CUDAExecutionProvider" not in active_providers:
                    raise RuntimeError(f"CUDA not active, providers={active_providers}")
                worker_devices.append(int(device_id))
            except Exception as exc:
                reason = f"gpu:{device_id} init failed: {exc}"
                skipped_devices.append(reason)
                print(f"[warn] skip gpu:{device_id} for ref stage (init failed): {exc}")
        if not worker_devices:
            print("[warn] no usable GPU device found for ref stage, fallback to CPU worker")
            worker_devices = [None]
    else:
        if not cuda_available:
            print("[warn] CUDAExecutionProvider unavailable for ref stage, fallback to CPU worker")
        worker_devices = [None]

    stats["gpu_usable"] = [int(item) for item in worker_devices if item is not None]
    stats["gpu_skipped"] = skipped_devices

    ref_items = sorted(references.items(), key=lambda item: item[0])
    assignments: List[Tuple[Optional[int], List[Tuple[str, List[str]]]]] = [
        (device_id, []) for device_id in worker_devices
    ]
    if args.gpu_task_split == "post-hash":
        for reference_id, raw_paths in ref_items:
            index = stable_post_bucket(reference_id, len(assignments))
            assignments[index][1].append((reference_id, raw_paths))
    else:
        for index, item in enumerate(ref_items):
            assignments[index % len(assignments)][1].append(item)

    assignment_info: Dict[str, int] = {}
    for device_id, shard in assignments:
        label = "cpu" if device_id is None else f"gpu:{device_id}"
        assignment_info[label] = len(shard)
    stats["gpu_worker_assignments"] = assignment_info

    print(f"Reference stage providers: {available}")
    print(f"Reference stage requested GPUs: {requested_devices}")
    print(f"Reference stage usable GPUs: {stats['gpu_usable']}")
    print(f"Reference stage device split ({args.gpu_task_split}): {assignment_info}")

    result: Dict[str, ReferenceInfo] = {}

    def record_result(reference_id: str, info: ReferenceInfo, device_label: str) -> None:
        if reference_id in result:
            return
        result[reference_id] = info
        stats["references_processed"] += 1
        stats["reference_images_scanned"] += int(info.image_count)
        stats["reference_images_ready"] += int(info.valid_count)

        status = str(info.status or "UNKNOWN")
        stats["status_counts"][status] += 1
        if status == "OK":
            stats["references_ok"] += 1
        else:
            stats["references_failed"] += 1

        ref_counter: Dict[str, int] = stats["gpu_worker_processed_refs"]
        image_counter: Dict[str, int] = stats["gpu_worker_processed_images"]
        ref_counter[device_label] = int(ref_counter.get(device_label, 0)) + 1
        image_counter[device_label] = int(image_counter.get(device_label, 0)) + int(info.image_count)

    def reference_worker_loop(
        worker_id: int,
        device_id: Optional[int],
        shard_items: Sequence[Tuple[str, List[str]]],
        result_queue: "queue.Queue[dict]",
    ) -> None:
        device_label = "cpu" if device_id is None else f"gpu:{device_id}"
        try:
            app = init_model(
                model_pack=args.model_pack,
                model_root=args.model_root,
                first_det_size=detect_passes[0].input_size,
                det_thresh=args.det_thresh,
                cuda_device_id=device_id,
                allow_cpu_fallback=True,
            )
            if device_id is not None:
                active_providers = get_active_providers(app)
                if "CUDAExecutionProvider" not in active_providers:
                    raise RuntimeError(
                        f"CUDA not active on gpu:{device_id}, providers={active_providers}"
                    )
        except Exception as exc:
            error_message = f"worker init failed on {device_label}: {exc}"
            result_queue.put(
                {
                    "kind": "worker_init_failed",
                    "worker_id": worker_id,
                    "device": device_label,
                    "error": error_message,
                }
            )
            for reference_id, raw_paths in shard_items:
                info = build_unloaded_reference_info(
                    reference_id=reference_id,
                    raw_paths=raw_paths,
                    base_dir=base_dir,
                    reason=error_message,
                    status="WORKER_INIT_ERROR",
                )
                result_queue.put(
                    {
                        "kind": "result",
                        "worker_id": worker_id,
                        "device": device_label,
                        "reference_id": reference_id,
                        "info": info,
                    }
                )
            result_queue.put(
                {
                    "kind": "worker_done",
                    "worker_id": worker_id,
                    "device": device_label,
                }
            )
            return

        for shard_idx, (reference_id, raw_paths) in enumerate(shard_items, 1):
            try:
                info = build_reference_info_with_app(
                    app=app,
                    reference_id=reference_id,
                    raw_paths=raw_paths,
                    base_dir=base_dir,
                    detect_passes=detect_passes,
                    args=args,
                    reference_cache=reference_cache,
                )
            except Exception as exc:
                info = build_unloaded_reference_info(
                    reference_id=reference_id,
                    raw_paths=raw_paths,
                    base_dir=base_dir,
                    reason=f"reference task error: {exc}",
                    status="REFERENCE_TASK_ERROR",
                )
            result_queue.put(
                {
                    "kind": "result",
                    "worker_id": worker_id,
                    "device": device_label,
                    "reference_id": reference_id,
                    "info": info,
                }
            )
            if shard_idx % 100 == 0:
                print(
                    f"[ref-progress-worker] worker={worker_id} device={device_label} "
                    f"processed={shard_idx}/{len(shard_items)}"
                )

        result_queue.put(
            {
                "kind": "worker_done",
                "worker_id": worker_id,
                "device": device_label,
            }
        )

    start = time.time()
    result_queue: "queue.Queue[dict]" = queue.Queue(maxsize=max(64, int(args.gpu_result_queue_size)))
    workers: List[threading.Thread] = []

    for worker_id, (device_id, shard_items) in enumerate(assignments):
        if not shard_items:
            continue
        thread = threading.Thread(
            target=reference_worker_loop,
            args=(worker_id, device_id, shard_items, result_queue),
            daemon=True,
            name=f"ref-worker-{worker_id}",
        )
        thread.start()
        workers.append(thread)

    stats["worker_count"] = len(workers)
    remaining_workers = len(workers)
    ref_log_every = max(100, int(args.log_every_images)) if args.log_every_images > 0 else 0

    try:
        while remaining_workers > 0:
            try:
                message = result_queue.get(timeout=5)
            except queue.Empty:
                alive_workers = sum(1 for worker in workers if worker.is_alive())
                if alive_workers == 0:
                    break
                continue

            kind = message.get("kind")
            if kind == "worker_done":
                remaining_workers -= 1
                continue

            if kind == "worker_init_failed":
                stats["worker_init_failures"] += 1
                error_text = str(message.get("error") or "worker init failed")
                skipped_devices.append(error_text)
                continue

            if kind != "result":
                continue

            info = message.get("info")
            reference_id = str(message.get("reference_id") or "")
            device_label = str(message.get("device") or "unknown")
            if not reference_id or not isinstance(info, ReferenceInfo):
                continue

            record_result(reference_id, info, device_label)

            if ref_log_every > 0 and stats["references_processed"] % ref_log_every == 0:
                elapsed = time.time() - start
                ref_speed = stats["references_processed"] / max(elapsed, 1e-6)
                img_speed = stats["reference_images_scanned"] / max(elapsed, 1e-6)
                remaining = max(total_refs - stats["references_processed"], 0)
                eta_seconds = remaining / max(ref_speed, 0.01)
                eta_str = (
                    f"{eta_seconds/60:.1f}min" if eta_seconds < 3600 else f"{eta_seconds/3600:.1f}h"
                )
                print(
                    f"[ref-progress] {stats['references_processed']}/{total_refs} "
                    f"ok={stats['references_ok']} fail={stats['references_failed']} "
                    f"ref_speed={ref_speed:.2f} ref/s img_speed={img_speed:.2f} img/s "
                    f"ETA={eta_str}"
                )
    finally:
        for worker in workers:
            worker.join(timeout=2)

    missing_reference_ids = sorted(set(references.keys()) - set(result.keys()))
    if missing_reference_ids:
        print(
            f"[warn] ref stage missing {len(missing_reference_ids)} references from workers; "
            "marking as WORKER_RUNTIME_ERROR"
        )
        for reference_id in missing_reference_ids:
            info = build_unloaded_reference_info(
                reference_id=reference_id,
                raw_paths=references.get(reference_id, []),
                base_dir=base_dir,
                reason="worker terminated before returning result",
                status="WORKER_RUNTIME_ERROR",
            )
            record_result(reference_id, info, "system")

    elapsed = time.time() - start
    stats["elapsed_seconds"] = elapsed
    stats["references_per_second"] = stats["references_processed"] / max(elapsed, 1e-6)
    stats["images_per_second"] = stats["reference_images_scanned"] / max(elapsed, 1e-6)
    stats["status_counts"] = dict(stats["status_counts"])
    stats["gpu_skipped"] = skipped_devices
    return result, stats

def build_unloaded_reference_info(
    reference_id: str,
    raw_paths: Sequence[str],
    base_dir: Path,
    reason: str,
    status: str = "NOT_LOADED",
) -> ReferenceInfo:
    resolved_paths = [str(resolve_path(path_text, base_dir)) for path_text in raw_paths]
    return ReferenceInfo(
        reference_id=reference_id,
        raw_paths=list(raw_paths),
        resolved_paths=resolved_paths,
        valid_image_paths=[],
        valid_det_scores=[],
        embedding_matrix=None,
        embedding_norms=None,
        status=status,
        error_message=reason,
    )

# -----------------------------------------------------------------------------
# 结果行构建
# -----------------------------------------------------------------------------

def make_result_base_row(
    run_ctx: RunContext,
    args: argparse.Namespace,
    model_pack: str,
    task_key: str,
    reference: ReferenceInfo,
    post_id: str,
    post_bucket: int,
    image_id: Optional[str],
    image_path: Optional[str],
    image_width: Optional[int],
    image_height: Optional[int],
    det_face_count: int,
) -> dict:
    return {
        "run_id": run_ctx.run_id,
        "run_utc": run_ctx.run_utc,
        "run_mode": args.run_mode,
        "run_date": run_ctx.run_date,
        "task_key": task_key,
        "model_pack": model_pack,
        "reference_id": reference.reference_id,
        "reference_image_path": reference.canonical_path,
        "reference_status": reference.status,
        "reference_det_score": reference.best_det_score,
        "reference_image_count": int(reference.image_count),
        "reference_valid_count": int(reference.valid_count),
        "post_id": post_id,
        "post_bucket": int(post_bucket),
        "pair_id": f"{reference.reference_id}::{post_id}",
        "post_image_id": image_id,
        "post_image_path": image_path,
        "image_width": image_width,
        "image_height": image_height,
        "det_face_count": int(det_face_count),
        "selected_face_index": None,
        "detect_pass": None,
        "detect_size": None,
        "detect_flip": None,
        "det_score": None,
        "bbox_x1": None,
        "bbox_y1": None,
        "bbox_x2": None,
        "bbox_y2": None,
        "bbox_x1_norm": None,
        "bbox_y1_norm": None,
        "bbox_x2_norm": None,
        "bbox_y2_norm": None,
        "similarity": None,
        "similarity_agg_mode": args.reference_agg,
        "best_reference_image_path": None,
        "best_reference_det_score": None,
        "pose_roll_deg": None,
        "pose_yaw_proxy": None,
        "pose_pitch_proxy": None,
        "pose_bucket": None,
        "decision": None,
        "match_threshold": float(args.match_threshold),
        "suspect_threshold": float(args.suspect_threshold),
        "det_thresh": float(args.det_thresh),
        "det_thresh_fallback": float(args.det_thresh_fallback),
        "error_code": None,
        "error_message": None,
    }

def make_cache_image_row(
    run_ctx: RunContext,
    args: argparse.Namespace,
    task: ImageTask,
    post_bucket: int,
    resolved_path: str,
    image_width: Optional[int],
    image_height: Optional[int],
    image_status: str,
    det_face_count: int,
    error_code: Optional[str],
    error_message: Optional[str],
) -> dict:
    return {
        "run_id": run_ctx.run_id,
        "run_utc": run_ctx.run_utc,
        "run_mode": args.run_mode,
        "run_date": run_ctx.run_date,
        "task_key": task.task_key,
        "post_id": task.post_id,
        "post_bucket": int(post_bucket),
        "post_image_id": task.image_id,
        "post_image_path": resolved_path,
        "image_width": image_width,
        "image_height": image_height,
        "row_type": "image",
        "image_status": image_status,
        "det_face_count": int(det_face_count),
        "selected_face_index": None,
        "detect_pass": None,
        "detect_size": None,
        "detect_flip": None,
        "det_score": None,
        "bbox_x1": None,
        "bbox_y1": None,
        "bbox_x2": None,
        "bbox_y2": None,
        "bbox_x1_norm": None,
        "bbox_y1_norm": None,
        "bbox_x2_norm": None,
        "bbox_y2_norm": None,
        "embedding": None,
        "pose_roll_deg": None,
        "pose_yaw_proxy": None,
        "pose_pitch_proxy": None,
        "pose_bucket": None,
        "error_code": error_code,
        "error_message": error_message,
    }

def make_cache_face_row(
    run_ctx: RunContext,
    args: argparse.Namespace,
    task: ImageTask,
    post_bucket: int,
    resolved_path: str,
    image_width: int,
    image_height: int,
    det_face_count: int,
    face_index: int,
    face: Face,
) -> Optional[dict]:
    embedding = getattr(face, "embedding", None)
    if embedding is None:
        return None
    bbox = np.asarray(getattr(face, "bbox", None), dtype=np.float32)
    if bbox.shape[0] < 4:
        return None

    x1n, y1n, x2n, y2n = normalize_bbox(bbox, image_width, image_height)
    kps = getattr(face, "kps", None)
    roll_deg, yaw_proxy, pitch_proxy, pose_bucket = compute_pose_features(kps)

    return {
        "run_id": run_ctx.run_id,
        "run_utc": run_ctx.run_utc,
        "run_mode": args.run_mode,
        "run_date": run_ctx.run_date,
        "task_key": task.task_key,
        "post_id": task.post_id,
        "post_bucket": int(post_bucket),
        "post_image_id": task.image_id,
        "post_image_path": resolved_path,
        "image_width": int(image_width),
        "image_height": int(image_height),
        "row_type": "face",
        "image_status": "OK",
        "det_face_count": int(det_face_count),
        "selected_face_index": int(face_index),
        "detect_pass": getattr(face, "detect_pass", None),
        "detect_size": getattr(face, "detect_size", None),
        "detect_flip": bool(getattr(face, "detect_flip", False)),
        "det_score": float(getattr(face, "det_score", 0.0) or 0.0),
        "bbox_x1": float(bbox[0]),
        "bbox_y1": float(bbox[1]),
        "bbox_x2": float(bbox[2]),
        "bbox_y2": float(bbox[3]),
        "bbox_x1_norm": x1n,
        "bbox_y1_norm": y1n,
        "bbox_x2_norm": x2n,
        "bbox_y2_norm": y2n,
        "embedding": embedding.astype(np.float32).tolist(),
        "pose_roll_deg": roll_deg,
        "pose_yaw_proxy": yaw_proxy,
        "pose_pitch_proxy": pitch_proxy,
        "pose_bucket": pose_bucket,
        "error_code": None,
        "error_message": None,
    }

# -----------------------------------------------------------------------------
# 比对逻辑（基于缓存人脸）
# -----------------------------------------------------------------------------

def compare_reference_with_cached_faces(
    reference: ReferenceInfo,
    cached_faces: Sequence[dict],
    image_shape: Tuple[int, int],
    args: argparse.Namespace,
    base_row: dict,
) -> List[dict]:
    if (
        reference.embedding_matrix is None
        or reference.embedding_norms is None
        or reference.embedding_matrix.shape[0] == 0
    ):
        row = dict(base_row)
        row["decision"] = "REFERENCE_INVALID"
        row["error_code"] = "REFERENCE_INVALID"
        row["error_message"] = reference.error_message
        return [row]

    if not cached_faces:
        row = dict(base_row)
        row["decision"] = "NO_FACE"
        return [row]

    rows: List[dict] = []
    scored_faces: List[Tuple[dict, float, int]] = []

    reference_embeddings = reference.embedding_matrix
    reference_norms = reference.embedding_norms

    for face_row in cached_faces:
        embedding_values = face_row.get("embedding")
        if not embedding_values:
            continue
        face_embedding = np.asarray(embedding_values, dtype=np.float32)
        if face_embedding.ndim != 1:
            continue
        face_norm = float(norm(face_embedding))
        if face_norm <= 0:
            continue

        denom = reference_norms * face_norm
        valid = denom > 0
        if not np.any(valid):
            continue

        dots = reference_embeddings @ face_embedding
        similarities = np.full(reference_embeddings.shape[0], -1.0, dtype=np.float32)
        similarities[valid] = dots[valid] / denom[valid]
        best_ref_idx = int(np.argmax(similarities))

        if args.reference_agg == "mean":
            agg_sim = float(np.mean(similarities[valid]))
        else:
            agg_sim = float(np.max(similarities))

        scored_faces.append((face_row, agg_sim, best_ref_idx))

    if not scored_faces:
        row = dict(base_row)
        row["decision"] = "NO_EMBEDDING"
        row["error_code"] = "NO_EMBEDDING"
        row["error_message"] = "no valid face embedding found in cache"
        return [row]

    if args.emit_all_faces:
        picked = scored_faces
    else:
        picked = [max(scored_faces, key=lambda item: item[1])]

    image_height, image_width = image_shape
    for face_row, similarity, best_ref_idx in picked:
        row = dict(base_row)
        row["selected_face_index"] = face_row.get("selected_face_index")
        row["detect_pass"] = face_row.get("detect_pass")
        row["detect_size"] = face_row.get("detect_size")
        row["detect_flip"] = face_row.get("detect_flip")
        row["det_score"] = face_row.get("det_score")

        bbox = np.array(
            [
                face_row.get("bbox_x1"),
                face_row.get("bbox_y1"),
                face_row.get("bbox_x2"),
                face_row.get("bbox_y2"),
            ],
            dtype=np.float32,
        )
        if np.any(np.isnan(bbox)):
            continue

        row["bbox_x1"] = float(bbox[0])
        row["bbox_y1"] = float(bbox[1])
        row["bbox_x2"] = float(bbox[2])
        row["bbox_y2"] = float(bbox[3])
        x1n, y1n, x2n, y2n = normalize_bbox(bbox, image_width, image_height)
        row["bbox_x1_norm"] = x1n
        row["bbox_y1_norm"] = y1n
        row["bbox_x2_norm"] = x2n
        row["bbox_y2_norm"] = y2n

        row["similarity"] = float(similarity)
        row["best_reference_image_path"] = reference.valid_image_paths[best_ref_idx]
        row["best_reference_det_score"] = float(reference.valid_det_scores[best_ref_idx])

        row["pose_roll_deg"] = face_row.get("pose_roll_deg")
        row["pose_yaw_proxy"] = face_row.get("pose_yaw_proxy")
        row["pose_pitch_proxy"] = face_row.get("pose_pitch_proxy")
        row["pose_bucket"] = face_row.get("pose_bucket")

        row["decision"] = decision_from_similarity(
            float(similarity), args.match_threshold, args.suspect_threshold
        )
        rows.append(row)

    if not rows:
        row = dict(base_row)
        row["decision"] = "NO_EMBEDDING"
        row["error_code"] = "NO_EMBEDDING"
        row["error_message"] = "no valid face rows could be materialized"
        return [row]
    return rows

def sanitize_relative_output_path(path_text: str) -> Path:
    normalized = str(path_text or "").replace("\\", "/").strip()
    if len(normalized) >= 2 and normalized[1] == ":":
        normalized = normalized[2:]
    normalized = normalized.lstrip("/")

    parts: List[str] = []
    for part in normalized.split("/"):
        token = part.strip()
        if not token or token in {".", ".."}:
            continue
        token = token.replace(":", "_")
        parts.append(token)

    if not parts:
        return Path("unknown.jpg")
    return Path(*parts)

def flatten_safe_token(path_text: str) -> str:
    normalized = sanitize_relative_output_path(path_text)
    tokens = [part for part in normalized.parts if part]
    if not tokens:
        return "unknown"
    return "__".join(tokens)

def build_annotated_image_output_path(
    annotated_run_dir: Path,
    base_dir: Path,
    post_id: str,
    image_id: str,
    image_path: str,
) -> Path:
    """构建标注图输出路径（扁平写入 annotated 根目录）。

    约束：
    - 不再保留原始相对路径层级，所有图片直接写到 annotated_run_dir。
    - 通过 post_id + image 名 + 稳定 hash 生成文件名，避免不同来源同名覆盖。
    """
    if is_http_url(image_path):
        parsed = urlparse(image_path)
        parsed_path = Path(parsed.path)
        source_for_hash = image_path
        suffix = parsed_path.suffix.lower()
        image_token_source = parsed_path.stem or (
            clean_optional_text(image_id) or Path(image_path).stem
        )
    else:
        resolved = resolve_path(image_path, base_dir)
        source_for_hash = str(resolved)
        suffix = resolved.suffix.lower()
        image_token_source = resolved.stem or (
            clean_optional_text(image_id) or Path(image_path).stem
        )

    if suffix not in IMAGE_EXTS:
        suffix = ".jpg"

    post_token = flatten_safe_token(post_id)
    image_token = flatten_safe_token(image_token_source)

    hash_key = stable_hash(
        {
            "post_id": post_id,
            "image_id": image_id,
            "image_path": source_for_hash,
        }
    )[:10]

    base_name = f"{post_token}__{image_token}"
    if len(base_name) > MAX_ANNOTATED_BASE_NAME_LENGTH:
        base_name = base_name[:MAX_ANNOTATED_BASE_NAME_LENGTH]

    file_name = f"{base_name}__{hash_key}{suffix}"
    return annotated_run_dir / file_name

def get_decision_draw_color(decision: str) -> Tuple[int, int, int]:
    mapping: Dict[str, Tuple[int, int, int]] = {
        "MATCH": (40, 200, 40),
        "MAYBE": (0, 215, 255),
        "NO_MATCH": (60, 60, 230),
        "NO_FACE": (200, 200, 40),
        "NO_EMBEDDING": (180, 120, 255),
    }
    return mapping.get(decision, (200, 200, 200))

def draw_outlined_text(
    image: np.ndarray,
    text: str,
    origin: Tuple[int, int],
    color: Tuple[int, int, int],
    font_scale: float = 0.45,
    thickness: int = 1,
) -> None:
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (0, 0, 0),
        thickness + 2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        text,
        origin,
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        color,
        thickness,
        cv2.LINE_AA,
    )

def write_annotated_match_image(
    annotated_run_dir: Path,
    base_dir: Path,
    post_id: str,
    image_id: str,
    image_path: str,
    image_status: str,
    face_rows: Sequence[dict],
    result_rows: Sequence[dict],
) -> Tuple[bool, Optional[str], Optional[str]]:
    if is_http_url(image_path):
        if requests is None:
            return False, None, "requests is required for URL annotation image loading"
        session: Optional["requests_types.Session"] = None
        try:
            session = create_http_session(pool_size=2, retries=1, backoff_seconds=0.1)
            image = load_image_from_http(
                image_path,
                session=session,
                timeout_seconds=20.0,
            )
        except Exception as exc:
            return False, None, f"cannot read image for annotation: {image_path} ({exc})"
        finally:
            if session is not None:
                try:
                    session.close()
                except Exception:
                    pass
    else:
        resolved = resolve_path(image_path, base_dir)
        image = cv2.imread(str(resolved))
        if image is None:
            return False, None, f"cannot read image for annotation: {resolved}"

    best_rows_by_face: Dict[int, dict] = {}
    for row in result_rows:
        selected_face_index = row.get("selected_face_index")
        similarity = row.get("similarity")
        if selected_face_index is None or similarity is None:
            continue
        try:
            face_idx = int(selected_face_index)
            sim = float(similarity)
        except Exception:
            continue

        current = best_rows_by_face.get(face_idx)
        if current is None:
            best_rows_by_face[face_idx] = row
            continue

        current_similarity = current.get("similarity")
        try:
            current_value = float(current_similarity) if current_similarity is not None else -1.0
        except Exception:
            current_value = -1.0
        if sim > current_value:
            best_rows_by_face[face_idx] = row

    decision_counts: Dict[str, int] = defaultdict(int)
    for row in result_rows:
        decision = str(row.get("decision") or "UNKNOWN")
        decision_counts[decision] += 1

    image_height, image_width = image.shape[:2]
    def face_sort_key(row: dict) -> int:
        value = row.get("selected_face_index")
        if value is None:
            return -1
        try:
            return int(value)
        except Exception:
            return -1

    sorted_faces = sorted(face_rows, key=face_sort_key)

    for face_row in sorted_faces:
        selected_face_index = face_row.get("selected_face_index")
        if selected_face_index is None:
            continue
        try:
            face_idx = int(selected_face_index)
        except Exception:
            continue

        bbox_values = [
            face_row.get("bbox_x1"),
            face_row.get("bbox_y1"),
            face_row.get("bbox_x2"),
            face_row.get("bbox_y2"),
        ]
        if any(value is None for value in bbox_values):
            continue

        bbox = np.asarray(bbox_values, dtype=np.float32)
        if np.any(np.isnan(bbox)):
            continue

        x1 = int(np.clip(round(float(bbox[0])), 0, max(image_width - 1, 0)))
        y1 = int(np.clip(round(float(bbox[1])), 0, max(image_height - 1, 0)))
        x2 = int(np.clip(round(float(bbox[2])), 0, max(image_width - 1, 0)))
        y2 = int(np.clip(round(float(bbox[3])), 0, max(image_height - 1, 0)))
        if x2 <= x1 or y2 <= y1:
            continue

        best_row = best_rows_by_face.get(face_idx)
        if best_row is not None:
            decision = str(best_row.get("decision") or "UNKNOWN")
            similarity = best_row.get("similarity")
            reference_id = str(best_row.get("reference_id") or "")
            if len(reference_id) > 24:
                reference_id = reference_id[:21] + "..."
            label = f"f{face_idx} {decision}"
            if similarity is not None:
                try:
                    label += f" s={float(similarity):.3f}"
                except Exception:
                    pass
            if reference_id:
                label += f" r={reference_id}"
            color = get_decision_draw_color(decision)
        else:
            det_score = face_row.get("det_score")
            label = f"f{face_idx} DET"
            if det_score is not None:
                try:
                    label += f" d={float(det_score):.3f}"
                except Exception:
                    pass
            color = (220, 180, 60)

        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        text_y = y1 - 6 if y1 >= 20 else min(y2 + 16, image_height - 4)
        draw_outlined_text(image, label, (x1 + 2, text_y), color)

    summary_lines = [
        f"post={post_id} image={image_id}",
        f"status={image_status} faces={len(face_rows)} rows={len(result_rows)}",
    ]
    if decision_counts:
        ordered_counts = ", ".join(
            f"{key}:{decision_counts[key]}" for key in sorted(decision_counts.keys())
        )
        summary_lines.append(ordered_counts)

    text_y = 20
    for line in summary_lines:
        draw_outlined_text(image, line, (10, text_y), (255, 255, 255), font_scale=0.5)
        text_y += 18

    output_path = build_annotated_image_output_path(
        annotated_run_dir=annotated_run_dir,
        base_dir=base_dir,
        post_id=post_id,
        image_id=image_id,
        image_path=image_path,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    written = cv2.imwrite(str(output_path), image)
    if not written and output_path.suffix.lower() != ".jpg":
        fallback_path = output_path.with_suffix(".jpg")
        written = cv2.imwrite(str(fallback_path), image)
        if written:
            output_path = fallback_path

    if not written:
        return False, None, f"cv2.imwrite failed: {output_path}"
    return True, str(output_path), None

# -----------------------------------------------------------------------------
# 缓存阶段
# -----------------------------------------------------------------------------

def run_cache_stage(
    args: argparse.Namespace,
    run_ctx: RunContext,
    state: SQLiteStateStore,
    base_dir: Path,
    detect_passes: Sequence[DetectPass],
    tasks: Sequence[ImageTask],
) -> dict:
    def split_tasks_for_devices(
        claimable_tasks: Sequence[ImageTask],
        worker_devices: Sequence[Optional[int]],
        strategy: str,
    ) -> List[Tuple[Optional[int], List[ImageTask]]]:
        assignments: List[Tuple[Optional[int], List[ImageTask]]] = [
            (device_id, []) for device_id in worker_devices
        ]
        if not assignments:
            return assignments

        if strategy == "post-hash":
            for task in claimable_tasks:
                index = stable_post_bucket(task.post_id, len(assignments))
                assignments[index][1].append(task)
        else:
            for index, task in enumerate(claimable_tasks):
                assignments[index % len(assignments)][1].append(task)
        return assignments

    def process_cache_task_with_app(
        app: FaceAnalysis,
        task: ImageTask,
        image_source: str,
        image: Optional[np.ndarray],
        image_read_error: Optional[str] = None,
    ) -> CacheTaskResult:
        post_bucket = stable_post_bucket(task.post_id, args.cache_bucket_count)
        partition_key = f"post_bucket/{post_bucket:04d}"

        try:
            if image is None:
                status_value = "IMAGE_READ_ERROR"
                error_message = image_read_error or f"cannot read image: {image_source}"
                image_row = make_cache_image_row(
                    run_ctx=run_ctx,
                    args=args,
                    task=task,
                    post_bucket=post_bucket,
                    resolved_path=image_source,
                    image_width=None,
                    image_height=None,
                    image_status=status_value,
                    det_face_count=0,
                    error_code=status_value,
                    error_message=error_message,
                )
                return CacheTaskResult(
                    task_key=task.task_key,
                    partition_key=partition_key,
                    image_status=status_value,
                    rows=[image_row],
                    face_rows=0,
                    success=True,
                )

            faces = detect_faces_with_strategy(
                app=app,
                image_bgr=image,
                detect_passes=detect_passes,
                detect_mode=args.det_mode,
                max_faces_per_image=args.max_faces_per_image,
                dedupe_iou=args.dedupe_iou,
                min_face_area_ratio=args.min_face_area_ratio,
                max_bbox_aspect=args.max_bbox_aspect,
            )

            det_face_count = len(faces)
            face_rows: List[dict] = []
            for face_index, face in enumerate(faces):
                row = make_cache_face_row(
                    run_ctx=run_ctx,
                    args=args,
                    task=task,
                    post_bucket=post_bucket,
                    resolved_path=image_source,
                    image_width=int(image.shape[1]),
                    image_height=int(image.shape[0]),
                    det_face_count=det_face_count,
                    face_index=face_index,
                    face=face,
                )
                if row is not None:
                    face_rows.append(row)

            if det_face_count == 0:
                image_status = "NO_FACE"
            elif not face_rows:
                image_status = "NO_EMBEDDING"
            else:
                image_status = "OK"

            image_row = make_cache_image_row(
                run_ctx=run_ctx,
                args=args,
                task=task,
                post_bucket=post_bucket,
                resolved_path=image_source,
                image_width=int(image.shape[1]),
                image_height=int(image.shape[0]),
                image_status=image_status,
                det_face_count=det_face_count,
                error_code=None,
                error_message=None,
            )

            rows = [image_row]
            rows.extend(face_rows)
            return CacheTaskResult(
                task_key=task.task_key,
                partition_key=partition_key,
                image_status=image_status,
                rows=rows,
                face_rows=len(face_rows),
                success=True,
            )
        except Exception as exc:
            return CacheTaskResult(
                task_key=task.task_key,
                partition_key=partition_key,
                image_status="CACHE_TASK_ERROR",
                rows=[],
                face_rows=0,
                success=False,
                error_code="CACHE_TASK_ERROR",
                error_message=str(exc),
            )

    def cache_worker_loop(
        worker_id: int,
        device_id: Optional[int],
        shard_tasks: Sequence[ImageTask],
        result_queue: "queue.Queue[dict]",
    ) -> None:
        device_label = "cpu" if device_id is None else f"gpu:{device_id}"
        print(f"[DEBUG] Worker {worker_id} ({device_label}): starting initialization...")

        try:
            app = init_model(
                model_pack=args.model_pack,
                model_root=args.model_root,
                first_det_size=detect_passes[0].input_size,
                det_thresh=args.det_thresh,
                cuda_device_id=device_id,
                allow_cpu_fallback=True,
            )
            if device_id is not None:
                active_providers = get_active_providers(app)
                if "CUDAExecutionProvider" not in active_providers:
                    raise RuntimeError(
                        f"CUDA not active on gpu:{device_id}, providers={active_providers}"
                    )
            print(f"[DEBUG] Worker {worker_id} ({device_label}): model initialized successfully")
        except Exception as exc:
            error_message = f"worker init failed on {device_label}: {exc}"
            print(f"[ERROR] Worker {worker_id} ({device_label}): {error_message}")
            for task in shard_tasks:
                post_bucket = stable_post_bucket(task.post_id, args.cache_bucket_count)
                partition_key = f"post_bucket/{post_bucket:04d}"
                result_queue.put(
                    {
                        "kind": "result",
                        "device": device_label,
                        "result": CacheTaskResult(
                            task_key=task.task_key,
                            partition_key=partition_key,
                            image_status="WORKER_INIT_ERROR",
                            rows=[],
                            face_rows=0,
                            success=False,
                            error_code="WORKER_INIT_ERROR",
                            error_message=error_message,
                        ),
                    }
                )
            result_queue.put(
                {
                    "kind": "worker_done",
                    "worker_id": worker_id,
                    "device": device_label,
                }
            )
            return

        session_local = threading.local()
        created_sessions: List["requests_types.Session"] = []
        created_sessions_lock = threading.Lock()

        def get_http_session() -> "requests_types.Session":
            existing = getattr(session_local, "session", None)
            if existing is not None:
                return existing
            session = create_http_session(
                pool_size=max(1, int(effective_prefetch_workers)),
                retries=int(args.cache_http_retries),
                backoff_seconds=float(args.cache_http_backoff),
            )
            with created_sessions_lock:
                created_sessions.append(session)
            session_local.session = session
            return session

        def resolve_source(task: ImageTask) -> str:
            return resolve_cache_image_source(
                task=task,
                base_dir=base_dir,
                image_base_url=args.cache_image_base_url,
                image_extension=args.cache_image_extension,
            )

        def load_source(source: str) -> Optional[np.ndarray]:
            if is_http_url(source):
                return load_image_from_http(
                    source,
                    session=get_http_session(),
                    timeout_seconds=float(args.cache_http_timeout),
                )
            return cv2.imread(source)

        print(
            f"[DEBUG] Worker {worker_id} ({device_label}): starting to process {len(shard_tasks)} tasks "
            f"(prefetch_workers={effective_prefetch_workers}, prefetch_inflight={effective_prefetch_inflight}, "
            f"consume_mode={args.prefetch_consume_mode})"
        )

        worker_error: Optional[str] = None
        try:
            image_iter = iter_prefetched_images(
                tasks=shard_tasks,
                resolve_source=resolve_source,
                load_image=load_source,
                workers=int(effective_prefetch_workers),
                inflight=int(effective_prefetch_inflight),
                consume_mode=args.prefetch_consume_mode,
            )
            for task_idx, (task, image_source, image, read_error) in enumerate(image_iter, 1):
                result = process_cache_task_with_app(
                    app=app,
                    task=task,
                    image_source=image_source,
                    image=image,
                    image_read_error=read_error,
                )
                result_queue.put(
                    {
                        "kind": "result",
                        "device": device_label,
                        "result": result,
                    }
                )
                if task_idx % 100 == 0:
                    print(
                        f"[DEBUG] Worker {worker_id} ({device_label}): "
                        f"processed {task_idx}/{len(shard_tasks)} tasks"
                    )
        except Exception as exc:
            worker_error = str(exc)
            print(
                f"[ERROR] Worker {worker_id} ({device_label}): "
                f"cache loop aborted: {worker_error}"
            )
        finally:
            for session in created_sessions:
                try:
                    session.close()
                except Exception:
                    pass

        if worker_error is None:
            print(f"[DEBUG] Worker {worker_id} ({device_label}): completed all {len(shard_tasks)} tasks")
        else:
            print(
                f"[warn] Worker {worker_id} ({device_label}) exited early; "
                "unfinished running tasks will be recovered on resume"
            )
        result_queue.put(
            {
                "kind": "worker_done",
                "worker_id": worker_id,
                "device": device_label,
            }
        )

    stage = "cache"
    recovered = state.recover_stale_running(stage, args.stale_running_seconds)

    cache_schema = get_cache_schema()
    cache_sink = PartitionedRollingParquetSink(
        base_dir=Path(run_ctx.cache_run_dir),
        file_prefix=f"cache_{run_ctx.run_label}",
        schema=cache_schema,
        flush_rows=args.cache_flush_rows,
        max_rows_per_file=args.cache_max_rows_per_file,
        max_file_mb=args.cache_max_file_mb,
        row_group_size=args.cache_row_group_size,
        compression=args.compression,
        max_open_partitions=args.max_open_cache_partitions,
    )

    effective_prefetch_workers = int(args.prefetch_workers)
    effective_prefetch_inflight = int(args.prefetch_inflight)

    stats = {
        "recovered_running": recovered,
        "tasks_total": len(tasks),
        "tasks_skipped_done": 0,
        "tasks_processed": 0,
        "tasks_failed": 0,
        "images_processed": 0,
        "rows_written": 0,
        "face_rows_written": 0,
        "image_status_counts": defaultdict(int),
        "image_source_mode": "url-template" if args.cache_image_base_url else "path",
        "image_base_url": args.cache_image_base_url,
        "prefetch_workers_per_worker": int(args.prefetch_workers),
        "prefetch_inflight_per_worker": int(args.prefetch_inflight),
        "cache_workers_per_gpu": int(args.cache_workers_per_gpu),
        "cache_workers_per_gpu_effective": int(args.cache_workers_per_gpu),
        "cache_prefetch_autoscale": bool(args.cache_prefetch_autoscale),
        "prefetch_workers_effective_per_worker": effective_prefetch_workers,
        "prefetch_inflight_effective_per_worker": effective_prefetch_inflight,
        "prefetch_consume_mode": args.prefetch_consume_mode,
        "gpu_worker_processed_images": defaultdict(int),
    }

    start = time.time()

    pending_tasks: List[ImageTask] = []
    print(f"[DEBUG] Checking task status for {len(tasks)} tasks...")
    for idx, task in enumerate(tasks, 1):
        status = state.task_status(stage, task.task_key)
        if status == "done":
            stats["tasks_skipped_done"] += 1
            continue
        pending_tasks.append(task)
        if idx % 1000 == 0:
            print(f"[DEBUG] Checked {idx}/{len(tasks)} tasks, {len(pending_tasks)} pending")
    print(f"[DEBUG] Task check complete: {len(pending_tasks)} pending, {stats['tasks_skipped_done']} already done")

    pending_tasks.sort(
        key=lambda task: (
            stable_post_bucket(task.post_id, args.cache_bucket_count),
            task.post_id,
            task.image_id,
        )
    )

    claimable_tasks: List[ImageTask] = []
    print(f"[DEBUG] Claiming {len(pending_tasks)} pending tasks...")
    for idx, task in enumerate(pending_tasks, 1):
        if state.claim_task(stage, task.task_key, args.max_retries):
            claimable_tasks.append(task)
        else:
            stats["tasks_skipped_done"] += 1
        if idx % 1000 == 0:
            print(f"[DEBUG] Claimed {idx}/{len(pending_tasks)} tasks, {len(claimable_tasks)} claimable")
    print(f"[DEBUG] Claim complete: {len(claimable_tasks)} claimable tasks")

    if not claimable_tasks:
        cache_sink.close()
        elapsed = time.time() - start
        stats["elapsed_seconds"] = elapsed
        stats["images_per_second"] = 0.0
        stats["image_status_counts"] = dict(stats["image_status_counts"])
        stats["gpu_worker_processed_images"] = {}
        stats["task_state_counts"] = state.stage_counts(stage)
        stats["gpu_worker_assignments"] = {}
        return stats

    available = ort.get_available_providers()
    cuda_available = "CUDAExecutionProvider" in available
    requested_devices = list(dict.fromkeys(args.gpu_device_ids_list))
    usable_gpu_devices: List[int] = []

    requested_workers_per_gpu = int(args.cache_workers_per_gpu)
    effective_workers_per_gpu = requested_workers_per_gpu

    if cuda_available and requested_devices:
        worker_devices = []
        for device_id in requested_devices:
            try:
                probe_app = init_model(
                    model_pack=args.model_pack,
                    model_root=args.model_root,
                    first_det_size=detect_passes[0].input_size,
                    det_thresh=args.det_thresh,
                    cuda_device_id=int(device_id),
                    allow_cpu_fallback=False,
                )
                active_providers = get_active_providers(probe_app)
                if "CUDAExecutionProvider" not in active_providers:
                    raise RuntimeError(
                        f"CUDA not active, providers={active_providers}"
                    )
                usable_gpu_devices.append(int(device_id))
            except Exception as exc:
                print(f"[warn] skip gpu:{device_id} (init failed): {exc}")
        if usable_gpu_devices:
            if args.cache_prefetch_autoscale:
                effective_workers_per_gpu = max(
                    1,
                    min(
                        requested_workers_per_gpu,
                        int(args.prefetch_workers),
                        int(args.prefetch_inflight),
                    ),
                )
                if effective_workers_per_gpu < requested_workers_per_gpu:
                    print(
                        "[warn] cache-workers-per-gpu reduced by autoscale: "
                        f"requested={requested_workers_per_gpu} "
                        f"effective={effective_workers_per_gpu} "
                        f"(prefetch_workers={args.prefetch_workers}, "
                        f"prefetch_inflight={args.prefetch_inflight})"
                    )
            worker_devices = []
            for device_id in usable_gpu_devices:
                worker_devices.extend([device_id] * effective_workers_per_gpu)
        else:
            print("[warn] no usable GPU device found, fallback to CPU worker")
            worker_devices = [None]
    else:
        if not cuda_available:
            print("[warn] CUDAExecutionProvider unavailable, fallback to CPU worker")
        worker_devices = [None]

    using_gpu_workers = bool(worker_devices) and all(device is not None for device in worker_devices)
    autoscale_divisor = effective_workers_per_gpu if (args.cache_prefetch_autoscale and using_gpu_workers) else 1
    if args.cache_prefetch_autoscale:
        effective_prefetch_workers = max(1, int(args.prefetch_workers) // autoscale_divisor)
        effective_prefetch_inflight = max(1, int(args.prefetch_inflight) // autoscale_divisor)
    else:
        effective_prefetch_workers = int(args.prefetch_workers)
        effective_prefetch_inflight = int(args.prefetch_inflight)

    stats["cache_workers_per_gpu_effective"] = int(effective_workers_per_gpu)
    stats["prefetch_workers_effective_per_worker"] = int(effective_prefetch_workers)
    stats["prefetch_inflight_effective_per_worker"] = int(effective_prefetch_inflight)
    stats["gpu_devices_usable"] = list(usable_gpu_devices)
    stats["cache_workers_total"] = len(worker_devices)
    print(
        "Cache workers/prefetch: "
        f"workers_per_gpu(requested={requested_workers_per_gpu}, effective={effective_workers_per_gpu}) "
        f"autoscale={args.cache_prefetch_autoscale} "
        f"configured=(workers={args.prefetch_workers}, inflight={args.prefetch_inflight}) "
        f"effective=(workers={effective_prefetch_workers}, inflight={effective_prefetch_inflight})"
    )

    assignments = split_tasks_for_devices(
        claimable_tasks=claimable_tasks,
        worker_devices=worker_devices,
        strategy=args.gpu_task_split,
    )

    assignment_info = {}
    for device_id, shard in assignments:
        label = "cpu" if device_id is None else f"gpu:{device_id}"
        assignment_info[label] = int(assignment_info.get(label, 0)) + len(shard)

    print(f"Cache stage device split ({args.gpu_task_split}): {assignment_info}")
    if args.cache_image_base_url:
        print(
            "Cache image source: url-template "
            f"({args.cache_image_base_url}/{{post_id}}/{{image_name}}.{args.cache_image_extension})"
        )
    else:
        print("Cache image source: task image_path (local path or URL)")
    print(f"[DEBUG] Starting {len(assignments)} cache workers...")
    print(f"[DEBUG] Total claimable tasks: {len(claimable_tasks)}")

    result_queue: "queue.Queue[dict]" = queue.Queue(maxsize=args.gpu_result_queue_size)
    workers: List[threading.Thread] = []

    for worker_id, (device_id, shard_tasks) in enumerate(assignments):
        if not shard_tasks:
            continue
        device_label = "cpu" if device_id is None else f"gpu:{device_id}"
        print(f"[DEBUG] Starting worker {worker_id} ({device_label}): {len(shard_tasks)} tasks")
        thread = threading.Thread(
            target=cache_worker_loop,
            args=(worker_id, device_id, shard_tasks, result_queue),
            daemon=True,
            name=f"cache-worker-{worker_id}",
        )
        thread.start()
        workers.append(thread)
    print(f"[DEBUG] All {len(workers)} cache workers started")

    remaining_workers = len(workers)

    try:
        while remaining_workers > 0:
            try:
                message = result_queue.get(timeout=5)
            except queue.Empty:
                alive_workers = sum(1 for worker in workers if worker.is_alive())
                if alive_workers == 0:
                    break
                continue
            kind = message.get("kind")

            if kind == "worker_done":
                remaining_workers -= 1
                continue

            result = message.get("result")
            if not isinstance(result, CacheTaskResult):
                continue

            worker_label = str(message.get("device") or "unknown")
            stats["gpu_worker_processed_images"][worker_label] += 1

            stats["images_processed"] += 1

            if result.success:
                for row in result.rows:
                    cache_sink.write_row(row, partition_key=result.partition_key)
                    stats["rows_written"] += 1
                stats["face_rows_written"] += result.face_rows
                stats["image_status_counts"][result.image_status] += 1
                state.mark_done(stage, result.task_key)
                stats["tasks_processed"] += 1
            else:
                state.mark_failed(
                    stage,
                    result.task_key,
                    result.error_code or "CACHE_TASK_ERROR",
                    result.error_message or "cache task failed",
                )
                stats["tasks_failed"] += 1

            if (
                args.log_every_images > 0
                and stats["images_processed"] % args.log_every_images == 0
            ):
                elapsed = time.time() - start
                speed = stats["images_processed"] / max(elapsed, 1e-6)
                eta_seconds = (len(claimable_tasks) - stats["images_processed"]) / max(speed, 0.01)
                eta_str = f"{eta_seconds/60:.1f}min" if eta_seconds < 3600 else f"{eta_seconds/3600:.1f}h"
                progress_pct = 100.0 * stats["images_processed"] / max(len(claimable_tasks), 1)
                print(
                    f"[cache-progress] {progress_pct:.1f}% ({stats['images_processed']}/{len(claimable_tasks)}) "
                    f"rows={stats['rows_written']} faces={stats['face_rows_written']} "
                    f"speed={speed:.2f} img/s ETA={eta_str} "
                    f"[done={stats['tasks_processed']} failed={stats['tasks_failed']}]"
                )

        if remaining_workers > 0:
            print(
                f"[warn] cache worker loop exited with {remaining_workers} "
                "unfinished worker(s); stale running tasks will be recovered on resume"
            )
    finally:
        for worker in workers:
            worker.join(timeout=2)
        cache_sink.close()

    elapsed = time.time() - start
    stats["elapsed_seconds"] = elapsed
    stats["images_per_second"] = stats["images_processed"] / max(elapsed, 1e-6)
    stats["image_status_counts"] = dict(stats["image_status_counts"])
    stats["gpu_worker_processed_images"] = dict(stats["gpu_worker_processed_images"])
    stats["gpu_worker_assignments"] = assignment_info
    stats["task_state_counts"] = state.stage_counts(stage)
    return stats

def run_cache_detection_summary_stage(
    args: argparse.Namespace,
    run_ctx: RunContext,
    cache_root: Path,
    summary_output_root: Path,
    file_prefix_filter: Optional[str],
    expected_run_id: Optional[str],
) -> dict:
    schema = get_cache_detection_summary_schema()
    columns = [field.name for field in schema]

    summary_output_root.mkdir(parents=True, exist_ok=True)
    sink = RollingParquetSink(
        output_dir=summary_output_root,
        file_prefix=f"cache_detection_{run_ctx.run_label}",
        schema=schema,
        flush_rows=args.cache_flush_rows,
        max_rows_per_file=args.cache_max_rows_per_file,
        max_file_mb=args.cache_max_file_mb,
        row_group_size=args.cache_row_group_size,
        compression=args.compression,
    )

    stats: Dict[str, Any] = {
        "files_scanned": 0,
        "rows_scanned": 0,
        "rows_written": 0,
        "image_rows_written": 0,
        "face_rows_written": 0,
    }
    start = time.time()

    post_bucket_root = cache_root / "post_bucket"
    if post_bucket_root.exists():
        bucket_dirs = sorted(post_bucket_root.glob("*"), key=lambda path: path.as_posix())
    else:
        bucket_dirs = []

    for bucket_dir in bucket_dirs:
        if not bucket_dir.is_dir():
            continue
        parquet_files = sorted(
            bucket_dir.glob("*.parquet"),
            key=lambda path: path.as_posix(),
        )
        if file_prefix_filter:
            parquet_files = [
                path
                for path in parquet_files
                if path.name.startswith(file_prefix_filter)
            ]

        for parquet_file in parquet_files:
            stats["files_scanned"] += 1
            file_reader = pq.ParquetFile(str(parquet_file))
            for batch in file_reader.iter_batches(batch_size=4096, columns=columns):
                rows = batch.to_pylist()
                stats["rows_scanned"] += len(rows)
                for row in rows:
                    if expected_run_id is not None and str(row.get("run_id") or "") != expected_run_id:
                        continue
                    sink.write_row(row)
                    stats["rows_written"] += 1
                    row_type = str(row.get("row_type") or "")
                    if row_type == "image":
                        stats["image_rows_written"] += 1
                    elif row_type == "face":
                        stats["face_rows_written"] += 1

    sink.close()

    elapsed = time.time() - start
    stats["elapsed_seconds"] = elapsed
    stats["rows_per_second"] = stats["rows_written"] / max(elapsed, 1e-6)
    stats["summary_output_root"] = str(summary_output_root)
    return stats

# -----------------------------------------------------------------------------
# 匹配阶段
# -----------------------------------------------------------------------------

def read_cache_bucket_rows(
    cache_root: Path,
    bucket: int,
    target_posts: set,
    file_prefix_filter: Optional[str] = None,
    expected_run_id: Optional[str] = None,
) -> Dict[Tuple[str, str], dict]:
    """读取单个 bucket 的 cache parquet，并按图片键去重。

    说明：
    - flat 目录下可能积累多次运行文件，按文件名倒序遍历（新文件优先）。
    - 对同一 (post_id, post_image_id) 只保留第一条命中的 image/face 集合。
    - 传入 file_prefix_filter/expected_run_id 可限制只读当前 run 的缓存，避免混读。
    """
    result: Dict[Tuple[str, str], dict] = {}
    bucket_dir = cache_root / "post_bucket" / f"{bucket:04d}"
    if not bucket_dir.exists():
        return result

    columns = [
        "run_id",
        "post_id",
        "post_image_id",
        "post_image_path",
        "image_width",
        "image_height",
        "row_type",
        "image_status",
        "det_face_count",
        "selected_face_index",
        "detect_pass",
        "detect_size",
        "detect_flip",
        "det_score",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "bbox_x1_norm",
        "bbox_y1_norm",
        "bbox_x2_norm",
        "bbox_y2_norm",
        "embedding",
        "pose_roll_deg",
        "pose_yaw_proxy",
        "pose_pitch_proxy",
        "pose_bucket",
        "error_code",
        "error_message",
    ]

    # bucket 目录是扁平文件布局，直接 glob 当前目录即可。
    # 按文件名倒序读取：文件名含 run 时间戳，顺序稳定且可复现。
    parquet_files = sorted(
        bucket_dir.glob("*.parquet"),
        key=lambda path: path.as_posix(),
        reverse=True,
    )
    if file_prefix_filter:
        parquet_files = [
            path
            for path in parquet_files
            if path.name.startswith(file_prefix_filter)
        ]

    for parquet_file in parquet_files:
        file_cache: Dict[Tuple[str, str], dict] = {}
        file_reader = pq.ParquetFile(str(parquet_file))
        for batch in file_reader.iter_batches(batch_size=4096, columns=columns):
            for row in batch.to_pylist():
                if expected_run_id is not None and str(row.get("run_id") or "") != expected_run_id:
                    continue
                post_id = row.get("post_id")
                if post_id not in target_posts:
                    continue
                image_id = row.get("post_image_id")
                if not image_id:
                    continue
                key = (post_id, image_id)
                bucket_item = file_cache.setdefault(
                    key,
                    {
                        "event": None,
                        "faces": [],
                    },
                )
                row_type = row.get("row_type")
                if row_type == "image":
                    bucket_item["event"] = row
                elif row_type == "face":
                    bucket_item["faces"].append(row)

        for key, value in file_cache.items():
            if key not in result:
                result[key] = value
    return result

def run_match_stage(
    args: argparse.Namespace,
    run_ctx: RunContext,
    state: SQLiteStateStore,
    base_dir: Path,
    model_pack: str,
    references_raw: Dict[str, List[str]],
    reference_infos: Dict[str, ReferenceInfo],
    post_to_refs: Dict[str, List[str]],
    post_images: Dict[str, List[Tuple[str, str]]],
    cache_input_root: Path,
    cache_file_prefix_filter: Optional[str] = None,
    cache_run_id_filter: Optional[str] = None,
) -> dict:
    """离线匹配阶段：读取 cache parquet，与参考 embedding 进行比对。

    参数说明（与 flat 输出相关）：
    - cache_file_prefix_filter / cache_run_id_filter 用于限制读取范围，
      在 full 模式下可只消费当前 run 的缓存，避免历史缓存混入。
    """
    stage = "match"
    recovered = state.recover_stale_running(stage, args.stale_running_seconds)

    result_schema = get_result_schema()
    result_sink = RollingParquetSink(
        output_dir=Path(run_ctx.result_run_dir),
        file_prefix=f"match_{run_ctx.run_label}",
        schema=result_schema,
        flush_rows=args.flush_rows,
        max_rows_per_file=args.max_rows_per_file,
        max_file_mb=args.max_file_mb,
        row_group_size=args.row_group_size,
        compression=args.compression,
    )

    posts = sorted(post_to_refs.keys())
    tasks_total_static = 0
    for post_id in posts:
        images = post_images.get(post_id, [])
        if images:
            tasks_total_static += len(images)
        else:
            tasks_total_static += 1

    stats = {
        "recovered_running": recovered,
        "tasks_total": 0,
        "tasks_total_static": tasks_total_static,
        "tasks_discovered": 0,
        "tasks_skipped_done": 0,
        "tasks_processed": 0,
        "tasks_failed": 0,
        "images_processed": 0,
        "rows_written": 0,
        "pairs_without_images": 0,
        "post_no_images_rows_emitted": 0,
        "decision_counts": defaultdict(int),
        "match_parallel_mode": args.match_parallel_mode,
        "bucket_prefetch_enabled": bool(args.match_bucket_prefetch),
        "bucket_merge_min_images": int(args.match_bucket_merge_min_images),
        "bucket_count_total": 0,
        "bucket_groups_total": 0,
        "bucket_groups_merged": 0,
    }

    start = time.time()
    unloaded_reference_cache: Dict[str, ReferenceInfo] = {}

    def get_reference_info(reference_id: str) -> ReferenceInfo:
        reference = reference_infos.get(reference_id)
        if reference is not None:
            return reference

        if reference_id in unloaded_reference_cache:
            return unloaded_reference_cache[reference_id]

        raw_paths = references_raw.get(reference_id, [])
        unloaded = build_unloaded_reference_info(
            reference_id=reference_id,
            raw_paths=raw_paths,
            base_dir=base_dir,
            reason="reference embedding not loaded for this run scope",
        )
        unloaded_reference_cache[reference_id] = unloaded
        return unloaded

    posts_by_bucket: Dict[int, List[str]] = defaultdict(list)
    for post_id in posts:
        posts_by_bucket[stable_post_bucket(post_id, args.cache_bucket_count)].append(post_id)

    match_pool: Optional[ThreadPoolExecutor] = None
    if args.match_workers > 1:
        match_pool = ThreadPoolExecutor(max_workers=args.match_workers)

    bucket_prefetch_pool: Optional[ThreadPoolExecutor] = None
    if args.match_bucket_prefetch:
        bucket_prefetch_pool = ThreadPoolExecutor(max_workers=1)

    def calc_post_task_count(post_id: str) -> int:
        images = post_images.get(post_id, [])
        return len(images) if images else 1

    sorted_buckets = sorted(posts_by_bucket.keys())
    bucket_items: List[Tuple[int, List[str], int]] = []
    for bucket in sorted_buckets:
        bucket_posts = sorted(posts_by_bucket[bucket])
        image_task_count = sum(calc_post_task_count(post_id) for post_id in bucket_posts)
        bucket_items.append((bucket, bucket_posts, image_task_count))

    merge_min = int(args.match_bucket_merge_min_images)
    bucket_groups: List[dict] = []
    if merge_min <= 0:
        for bucket, bucket_posts, image_task_count in bucket_items:
            bucket_groups.append(
                {
                    "buckets": [bucket],
                    "bucket_posts": {bucket: bucket_posts},
                    "posts": list(bucket_posts),
                    "image_tasks": image_task_count,
                }
            )
    else:
        current_buckets: List[int] = []
        current_bucket_posts: Dict[int, List[str]] = {}
        current_posts: List[str] = []
        current_image_tasks = 0
        for bucket, bucket_posts, image_task_count in bucket_items:
            current_buckets.append(bucket)
            current_bucket_posts[bucket] = bucket_posts
            current_posts.extend(bucket_posts)
            current_image_tasks += image_task_count
            if current_image_tasks >= merge_min:
                bucket_groups.append(
                    {
                        "buckets": list(current_buckets),
                        "bucket_posts": dict(current_bucket_posts),
                        "posts": sorted(current_posts),
                        "image_tasks": current_image_tasks,
                    }
                )
                current_buckets = []
                current_bucket_posts = {}
                current_posts = []
                current_image_tasks = 0
        if current_buckets:
            bucket_groups.append(
                {
                    "buckets": list(current_buckets),
                    "bucket_posts": dict(current_bucket_posts),
                    "posts": sorted(current_posts),
                    "image_tasks": current_image_tasks,
                }
            )

    total_buckets = len(sorted_buckets)
    merged_group_count = sum(1 for group in bucket_groups if len(group["buckets"]) > 1)
    stats["match_parallel_mode"] = args.match_parallel_mode
    stats["bucket_prefetch_enabled"] = bool(args.match_bucket_prefetch)
    stats["bucket_merge_min_images"] = merge_min
    stats["bucket_count_total"] = total_buckets
    stats["bucket_groups_total"] = len(bucket_groups)
    stats["bucket_groups_merged"] = merged_group_count

    print(f"[DEBUG] Match parallel mode: {args.match_parallel_mode}")
    print(
        "[DEBUG] Bucket scheduling: "
        f"buckets={total_buckets} groups={len(bucket_groups)} merged_groups={merged_group_count} "
        f"prefetch={args.match_bucket_prefetch} merge_min_images={merge_min}"
    )

    def load_cache_group_map(group: dict) -> Dict[Tuple[str, str], dict]:
        cache_map: Dict[Tuple[str, str], dict] = {}
        bucket_posts_map: Dict[int, List[str]] = group["bucket_posts"]
        for bucket in group["buckets"]:
            bucket_posts = bucket_posts_map.get(bucket, [])
            if not bucket_posts:
                continue
            bucket_map = read_cache_bucket_rows(
                cache_root=cache_input_root,
                bucket=bucket,
                target_posts=set(bucket_posts),
                file_prefix_filter=cache_file_prefix_filter,
                expected_run_id=cache_run_id_filter,
            )
            if bucket_map:
                cache_map.update(bucket_map)
        return cache_map

    def process_no_images_task(post_id: str, refs: Sequence[str], post_bucket: int) -> None:
        stats["pairs_without_images"] += len(refs)
        task_key = f"{post_id}::POST_NO_IMAGES"
        stats["tasks_total"] += 1
        stats["tasks_discovered"] = stats["tasks_total"]
        if not state.claim_task(stage, task_key, args.max_retries):
            stats["tasks_skipped_done"] += 1
            return
        try:
            if not args.emit_post_no_images_rows:
                state.mark_done(stage, task_key)
                stats["tasks_processed"] += 1
                return

            for ref_id in refs:
                reference = get_reference_info(ref_id)
                row = make_result_base_row(
                    run_ctx=run_ctx,
                    args=args,
                    model_pack=model_pack,
                    task_key=task_key,
                    reference=reference,
                    post_id=post_id,
                    post_bucket=post_bucket,
                    image_id=None,
                    image_path=None,
                    image_width=None,
                    image_height=None,
                    det_face_count=0,
                )
                row["decision"] = "POST_NO_IMAGES"
                row["error_code"] = "POST_NO_IMAGES"
                row["error_message"] = "no post image row found for post_id"
                result_sink.write_row(row)
                stats["rows_written"] += 1
                stats["post_no_images_rows_emitted"] += 1
                stats["decision_counts"][row["decision"]] += 1
            state.mark_done(stage, task_key)
            stats["tasks_processed"] += 1
        except Exception as exc:
            state.mark_failed(stage, task_key, "MATCH_TASK_ERROR", str(exc))
            stats["tasks_failed"] += 1

    def print_match_progress(group_idx: int, total_groups: int) -> None:
        elapsed = time.time() - start
        completed_tasks = (
            stats["tasks_processed"]
            + stats["tasks_skipped_done"]
            + stats["tasks_failed"]
        )
        speed = completed_tasks / max(elapsed, 1e-6)
        static_total = int(stats["tasks_total_static"])
        discovered_total = int(stats["tasks_discovered"])
        static_progress_pct = (
            100.0 * completed_tasks / max(static_total, 1)
            if static_total > 0
            else 0.0
        )
        discovered_progress_pct = (
            100.0 * completed_tasks / max(discovered_total, 1)
            if discovered_total > 0
            else 0.0
        )
        eta_seconds = (
            max(static_total - completed_tasks, 0) / max(speed, 0.01)
            if static_total > 0
            else 0.0
        )
        eta_str = f"{eta_seconds/60:.1f}min" if eta_seconds < 3600 else f"{eta_seconds/3600:.1f}h"
        print(
            f"[match-progress] static={static_progress_pct:.1f}% "
            f"({completed_tasks}/{static_total}) discovered={discovered_progress_pct:.1f}% "
            f"({completed_tasks}/{discovered_total}) "
            f"group={group_idx}/{total_groups} rows={stats['rows_written']} "
            f"speed={speed:.2f} task/s ETA={eta_str} "
            f"[done={stats['tasks_processed']} skipped={stats['tasks_skipped_done']} failed={stats['tasks_failed']}]"
        )

    def build_rows_for_image_task(item: dict) -> dict:
        post_id = item["post_id"]
        refs = item["refs"]
        image_id = item["image_id"]
        raw_image_path = item["raw_image_path"]
        post_bucket = int(item["post_bucket"])
        task_key = item["task_key"]
        cache_item = item["cache_item"]

        if is_http_url(raw_image_path):
            resolved = raw_image_path
        else:
            resolved = str(resolve_path(raw_image_path, base_dir))

        if cache_item is None:
            cache_miss_rows: List[dict] = []
            for ref_id in refs:
                reference = get_reference_info(ref_id)
                row = make_result_base_row(
                    run_ctx=run_ctx,
                    args=args,
                    model_pack=model_pack,
                    task_key=task_key,
                    reference=reference,
                    post_id=post_id,
                    post_bucket=post_bucket,
                    image_id=image_id,
                    image_path=resolved,
                    image_width=None,
                    image_height=None,
                    det_face_count=0,
                )
                row["decision"] = "CACHE_MISS"
                row["error_code"] = "CACHE_MISS"
                row["error_message"] = "cache row not found for image task"
                cache_miss_rows.append(row)
            return {
                "task_key": task_key,
                "post_id": post_id,
                "image_id": image_id,
                "image_path": resolved,
                "image_status": "CACHE_MISS",
                "face_rows": [],
                "rows": cache_miss_rows,
            }

        event_row = cache_item.get("event")
        face_rows = cache_item.get("faces") or []
        image_status = "OK"
        image_width = None
        image_height = None
        det_face_count = len(face_rows)
        image_path = resolved
        error_code = None
        error_message = None

        if event_row is not None:
            image_status = str(event_row.get("image_status") or "OK")
            image_width = event_row.get("image_width")
            image_height = event_row.get("image_height")
            det_face_count = int(event_row.get("det_face_count") or len(face_rows))
            image_path = event_row.get("post_image_path") or resolved
            error_code = event_row.get("error_code")
            error_message = event_row.get("error_message")

        if image_width is None or image_height is None:
            image_shape = (0, 0)
        else:
            image_shape = (int(image_height), int(image_width))

        def handle_reference(ref_id: str) -> List[dict]:
            reference = get_reference_info(ref_id)
            base_row = make_result_base_row(
                run_ctx=run_ctx,
                args=args,
                model_pack=model_pack,
                task_key=task_key,
                reference=reference,
                post_id=post_id,
                post_bucket=post_bucket,
                image_id=image_id,
                image_path=image_path,
                image_width=image_width,
                image_height=image_height,
                det_face_count=det_face_count,
            )

            if image_status == "IMAGE_READ_ERROR":
                row = dict(base_row)
                row["decision"] = "IMAGE_READ_ERROR"
                row["error_code"] = error_code or "IMAGE_READ_ERROR"
                row["error_message"] = error_message or "image read failed"
                return [row]

            if image_status == "NO_FACE":
                row = dict(base_row)
                row["decision"] = "NO_FACE"
                return [row]

            if image_status == "NO_EMBEDDING":
                row = dict(base_row)
                row["decision"] = "NO_EMBEDDING"
                row["error_code"] = "NO_EMBEDDING"
                row["error_message"] = "no valid post face embedding in cache"
                return [row]

            return compare_reference_with_cached_faces(
                reference=reference,
                cached_faces=face_rows,
                image_shape=image_shape,
                args=args,
                base_row=base_row,
            )

        all_rows: List[dict] = []
        for ref_id in refs:
            all_rows.extend(handle_reference(ref_id))
        return {
            "task_key": task_key,
            "post_id": post_id,
            "image_id": image_id,
            "image_path": image_path,
            "image_status": image_status,
            "face_rows": face_rows,
            "rows": all_rows,
        }

    prefetched_future: Optional[Future] = None
    images_completed_for_log = 0

    try:
        total_groups = len(bucket_groups)
        for group_idx, group in enumerate(bucket_groups, 1):
            group_buckets = group["buckets"]
            group_posts = group["posts"]
            group_label = (
                str(group_buckets[0])
                if len(group_buckets) == 1
                else f"{group_buckets[0]}-{group_buckets[-1]}"
            )
            print(
                f"[DEBUG] Processing bucket-group {group_idx}/{total_groups} "
                f"(buckets={group_label}, posts={len(group_posts)}, image_tasks~{group['image_tasks']})"
            )

            if prefetched_future is not None:
                cache_map = prefetched_future.result()
                prefetched_future = None
            else:
                cache_map = load_cache_group_map(group)

            if bucket_prefetch_pool is not None and group_idx < total_groups:
                next_group = bucket_groups[group_idx]
                prefetched_future = bucket_prefetch_pool.submit(load_cache_group_map, next_group)

            print(
                f"[DEBUG] Loaded {len(cache_map)} cache entries for bucket-group {group_idx}/{total_groups}"
            )

            if args.match_parallel_mode == "refs":
                for post_id in group_posts:
                    refs = post_to_refs[post_id]
                    images = post_images.get(post_id, [])
                    post_bucket = stable_post_bucket(post_id, args.cache_bucket_count)

                    if not images:
                        process_no_images_task(post_id=post_id, refs=refs, post_bucket=post_bucket)
                        continue

                    for image_id, raw_image_path in images:
                        task_key = f"{post_id}::{image_id}"
                        stats["tasks_total"] += 1
                        stats["tasks_discovered"] = stats["tasks_total"]
                        if not state.claim_task(stage, task_key, args.max_retries):
                            stats["tasks_skipped_done"] += 1
                            continue

                        stats["images_processed"] += 1
                        key = (post_id, image_id)
                        cache_item = cache_map.get(key)
                        if is_http_url(raw_image_path):
                            resolved = raw_image_path
                        else:
                            resolved = str(resolve_path(raw_image_path, base_dir))

                        try:
                            if cache_item is None:
                                cache_miss_rows: List[dict] = []
                                for ref_id in refs:
                                    reference = get_reference_info(ref_id)
                                    row = make_result_base_row(
                                        run_ctx=run_ctx,
                                        args=args,
                                        model_pack=model_pack,
                                        task_key=task_key,
                                        reference=reference,
                                        post_id=post_id,
                                        post_bucket=post_bucket,
                                        image_id=image_id,
                                        image_path=resolved,
                                        image_width=None,
                                        image_height=None,
                                        det_face_count=0,
                                    )
                                    row["decision"] = "CACHE_MISS"
                                    row["error_code"] = "CACHE_MISS"
                                    row["error_message"] = "cache row not found for image task"
                                    cache_miss_rows.append(row)

                                for row in cache_miss_rows:
                                    result_sink.write_row(row)
                                    stats["rows_written"] += 1
                                    stats["decision_counts"][row["decision"]] += 1

                                state.mark_done(stage, task_key)
                                stats["tasks_processed"] += 1
                                continue

                            event_row = cache_item.get("event")
                            face_rows = cache_item.get("faces") or []
                            image_status = "OK"
                            image_width = None
                            image_height = None
                            det_face_count = len(face_rows)
                            image_path = resolved
                            error_code = None
                            error_message = None

                            if event_row is not None:
                                image_status = str(event_row.get("image_status") or "OK")
                                image_width = event_row.get("image_width")
                                image_height = event_row.get("image_height")
                                det_face_count = int(event_row.get("det_face_count") or len(face_rows))
                                image_path = event_row.get("post_image_path") or resolved
                                error_code = event_row.get("error_code")
                                error_message = event_row.get("error_message")

                            if image_width is None or image_height is None:
                                image_shape = (0, 0)
                            else:
                                image_shape = (int(image_height), int(image_width))

                            def handle_reference(ref_id: str) -> List[dict]:
                                reference = get_reference_info(ref_id)
                                base_row = make_result_base_row(
                                    run_ctx=run_ctx,
                                    args=args,
                                    model_pack=model_pack,
                                    task_key=task_key,
                                    reference=reference,
                                    post_id=post_id,
                                    post_bucket=post_bucket,
                                    image_id=image_id,
                                    image_path=image_path,
                                    image_width=image_width,
                                    image_height=image_height,
                                    det_face_count=det_face_count,
                                )

                                if image_status == "IMAGE_READ_ERROR":
                                    row = dict(base_row)
                                    row["decision"] = "IMAGE_READ_ERROR"
                                    row["error_code"] = error_code or "IMAGE_READ_ERROR"
                                    row["error_message"] = error_message or "image read failed"
                                    return [row]

                                if image_status == "NO_FACE":
                                    row = dict(base_row)
                                    row["decision"] = "NO_FACE"
                                    return [row]

                                if image_status == "NO_EMBEDDING":
                                    row = dict(base_row)
                                    row["decision"] = "NO_EMBEDDING"
                                    row["error_code"] = "NO_EMBEDDING"
                                    row["error_message"] = "no valid post face embedding in cache"
                                    return [row]

                                return compare_reference_with_cached_faces(
                                    reference=reference,
                                    cached_faces=face_rows,
                                    image_shape=image_shape,
                                    args=args,
                                    base_row=base_row,
                                )

                            pool = match_pool
                            should_use_async = (
                                pool is not None
                                and len(refs) > int(args.match_ref_async_threshold)
                            )
                            if not should_use_async:
                                all_rows: List[dict] = []
                                for ref_id in refs:
                                    all_rows.extend(handle_reference(ref_id))
                            else:
                                if pool is None:
                                    raise RuntimeError("match pool is unavailable")
                                futures = [pool.submit(handle_reference, ref_id) for ref_id in refs]
                                all_rows = []
                                for future in futures:
                                    all_rows.extend(future.result())

                            for row in all_rows:
                                result_sink.write_row(row)
                                stats["rows_written"] += 1
                                stats["decision_counts"][str(row.get("decision") or "UNKNOWN")] += 1

                            state.mark_done(stage, task_key)
                            stats["tasks_processed"] += 1
                        except Exception as exc:
                            state.mark_failed(stage, task_key, "MATCH_TASK_ERROR", str(exc))
                            stats["tasks_failed"] += 1

                        if (
                            args.log_every_images > 0
                            and stats["images_processed"] % args.log_every_images == 0
                        ):
                            print_match_progress(group_idx=group_idx, total_groups=total_groups)
            else:
                claimed_items: List[dict] = []
                for post_id in group_posts:
                    refs = post_to_refs[post_id]
                    images = post_images.get(post_id, [])
                    post_bucket = stable_post_bucket(post_id, args.cache_bucket_count)

                    if not images:
                        process_no_images_task(post_id=post_id, refs=refs, post_bucket=post_bucket)
                        continue

                    for image_id, raw_image_path in images:
                        task_key = f"{post_id}::{image_id}"
                        stats["tasks_total"] += 1
                        stats["tasks_discovered"] = stats["tasks_total"]
                        if not state.claim_task(stage, task_key, args.max_retries):
                            stats["tasks_skipped_done"] += 1
                            continue

                        stats["images_processed"] += 1
                        claimed_items.append(
                            {
                                "task_key": task_key,
                                "post_id": post_id,
                                "post_bucket": post_bucket,
                                "image_id": image_id,
                                "raw_image_path": raw_image_path,
                                "refs": refs,
                                "cache_item": cache_map.get((post_id, image_id)),
                            }
                        )

                if not claimed_items:
                    continue

                if match_pool is None:
                    for item in claimed_items:
                        task_key = item["task_key"]
                        try:
                            payload = build_rows_for_image_task(item)
                            rows = payload["rows"]
                            for row in rows:
                                result_sink.write_row(row)
                                stats["rows_written"] += 1
                                stats["decision_counts"][str(row.get("decision") or "UNKNOWN")] += 1
                            state.mark_done(stage, task_key)
                            stats["tasks_processed"] += 1
                        except Exception as exc:
                            state.mark_failed(stage, task_key, "MATCH_TASK_ERROR", str(exc))
                            stats["tasks_failed"] += 1

                        images_completed_for_log += 1
                        if (
                            args.log_every_images > 0
                            and images_completed_for_log % args.log_every_images == 0
                        ):
                            print_match_progress(group_idx=group_idx, total_groups=total_groups)
                else:
                    futures_to_item: Dict[Future, dict] = {
                        match_pool.submit(build_rows_for_image_task, item): item for item in claimed_items
                    }
                    for future in as_completed(futures_to_item):
                        item = futures_to_item[future]
                        task_key = item["task_key"]
                        try:
                            payload = future.result()
                            rows = payload["rows"]
                            for row in rows:
                                result_sink.write_row(row)
                                stats["rows_written"] += 1
                                stats["decision_counts"][str(row.get("decision") or "UNKNOWN")] += 1
                            state.mark_done(stage, task_key)
                            stats["tasks_processed"] += 1
                        except Exception as exc:
                            state.mark_failed(stage, task_key, "MATCH_TASK_ERROR", str(exc))
                            stats["tasks_failed"] += 1

                        images_completed_for_log += 1
                        if (
                            args.log_every_images > 0
                            and images_completed_for_log % args.log_every_images == 0
                        ):
                            print_match_progress(group_idx=group_idx, total_groups=total_groups)
    finally:
        if prefetched_future is not None:
            try:
                prefetched_future.result(timeout=1)
            except Exception:
                pass
        if bucket_prefetch_pool is not None:
            bucket_prefetch_pool.shutdown(wait=True)
        if match_pool is not None:
            match_pool.shutdown(wait=True)
        result_sink.close()

    elapsed = time.time() - start
    stats["elapsed_seconds"] = elapsed
    stats["images_per_second"] = stats["images_processed"] / max(elapsed, 1e-6)
    stats["decision_counts"] = dict(stats["decision_counts"])
    stats["task_state_counts"] = state.stage_counts(stage)
    return stats

# -----------------------------------------------------------------------------
# 标注阶段
# -----------------------------------------------------------------------------

def infer_annotation_image_status(
    result_rows: Sequence[dict],
    cache_event_row: Optional[dict],
) -> str:
    if cache_event_row is not None:
        status = clean_optional_text(str(cache_event_row.get("image_status") or ""))
        if status:
            return status

    priority = [
        "CACHE_MISS",
        "IMAGE_READ_ERROR",
        "NO_FACE",
        "NO_EMBEDDING",
        "REFERENCE_INVALID",
        "POST_NO_IMAGES",
    ]
    decision_set = {str(row.get("decision") or "") for row in result_rows}
    for decision in priority:
        if decision in decision_set:
            return decision
    return "OK"

def collect_annotation_tasks_from_results(
    result_root: Path,
    sample_rate: float,
    file_prefix_filter: Optional[str],
    expected_run_id: Optional[str],
) -> Tuple[Dict[str, dict], dict]:
    tasks: Dict[str, dict] = {}
    sampling_cache: Dict[str, bool] = {}
    stats: Dict[str, Any] = {
        "result_files_scanned": 0,
        "result_rows_scanned": 0,
        "result_rows_matched_run": 0,
        "tasks_eligible": 0,
        "tasks_sampled": 0,
        "tasks_skipped_by_sample": 0,
    }

    parquet_files = sorted(
        result_root.glob("*.parquet"),
        key=lambda path: path.as_posix(),
    )
    if file_prefix_filter:
        parquet_files = [
            path for path in parquet_files if path.name.startswith(file_prefix_filter)
        ]

    columns = [
        "run_id",
        "task_key",
        "post_id",
        "post_bucket",
        "post_image_id",
        "post_image_path",
        "selected_face_index",
        "decision",
        "similarity",
        "reference_id",
        "error_code",
        "error_message",
    ]

    for parquet_file in parquet_files:
        stats["result_files_scanned"] += 1
        file_reader = pq.ParquetFile(str(parquet_file))
        for batch in file_reader.iter_batches(batch_size=4096, columns=columns):
            for row in batch.to_pylist():
                stats["result_rows_scanned"] += 1
                if expected_run_id is not None and str(row.get("run_id") or "") != expected_run_id:
                    continue
                stats["result_rows_matched_run"] += 1

                task_key = clean_optional_text(str(row.get("task_key") or ""))
                post_id = clean_optional_text(str(row.get("post_id") or ""))
                image_id = clean_optional_text(str(row.get("post_image_id") or ""))
                if task_key is None or post_id is None or image_id is None:
                    continue

                sampled = sampling_cache.get(task_key)
                if sampled is None:
                    sampled = stable_sample_by_key(task_key, sample_rate)
                    sampling_cache[task_key] = sampled
                    stats["tasks_eligible"] += 1
                    if sampled:
                        stats["tasks_sampled"] += 1
                    else:
                        stats["tasks_skipped_by_sample"] += 1

                if not sampled:
                    continue

                payload = tasks.get(task_key)
                if payload is None:
                    payload = {
                        "task_key": task_key,
                        "post_id": post_id,
                        "post_bucket": int(row.get("post_bucket") or 0),
                        "image_id": image_id,
                        "image_path": str(row.get("post_image_path") or ""),
                        "rows": [],
                    }
                    tasks[task_key] = payload
                payload["rows"].append(row)

    return tasks, stats

def run_annotation_stage(
    args: argparse.Namespace,
    run_ctx: RunContext,
    state: SQLiteStateStore,
    base_dir: Path,
    annotated_output_dir: Path,
    cache_input_root: Path,
    result_file_prefix_filter: Optional[str],
    result_run_id_filter: Optional[str],
    cache_file_prefix_filter: Optional[str],
    cache_run_id_filter: Optional[str],
) -> dict:
    stage = "annotate"
    recovered = state.recover_stale_running(stage, args.stale_running_seconds)
    start = time.time()

    stats: Dict[str, Any] = {
        "recovered_running": recovered,
        "tasks_total": 0,
        "tasks_skipped_done": 0,
        "tasks_processed": 0,
        "tasks_failed": 0,
        "cache_hits": 0,
        "cache_misses": 0,
        "annotated_images_written": 0,
        "annotated_images_failed": 0,
    }

    result_root = Path(run_ctx.result_run_dir)
    collected_tasks, collect_stats = collect_annotation_tasks_from_results(
        result_root=result_root,
        sample_rate=args.annotated_sample_rate,
        file_prefix_filter=result_file_prefix_filter,
        expected_run_id=result_run_id_filter,
    )
    stats.update(collect_stats)

    if not collected_tasks:
        elapsed = time.time() - start
        stats["elapsed_seconds"] = elapsed
        stats["images_per_second"] = 0.0
        stats["task_state_counts"] = state.stage_counts(stage)
        return stats

    tasks_by_bucket: Dict[int, List[dict]] = defaultdict(list)
    posts_by_bucket: Dict[int, set] = defaultdict(set)
    for payload in collected_tasks.values():
        bucket = int(payload.get("post_bucket") or 0)
        tasks_by_bucket[bucket].append(payload)
        posts_by_bucket[bucket].add(str(payload["post_id"]))

    stats["tasks_total"] = len(collected_tasks)
    warned_failures = 0

    for bucket in sorted(tasks_by_bucket.keys()):
        cache_map = read_cache_bucket_rows(
            cache_root=cache_input_root,
            bucket=bucket,
            target_posts=posts_by_bucket.get(bucket, set()),
            file_prefix_filter=cache_file_prefix_filter,
            expected_run_id=cache_run_id_filter,
        )

        for payload in sorted(tasks_by_bucket[bucket], key=lambda item: str(item["task_key"])):
            task_key = str(payload["task_key"])
            if not state.claim_task(stage, task_key, args.max_retries):
                stats["tasks_skipped_done"] += 1
                continue

            try:
                post_id = str(payload["post_id"])
                image_id = str(payload["image_id"])
                result_rows = payload["rows"]

                cache_item = cache_map.get((post_id, image_id))
                event_row = cache_item.get("event") if cache_item is not None else None
                face_rows_raw = cache_item.get("faces") if cache_item is not None else []
                face_rows = face_rows_raw if isinstance(face_rows_raw, list) else []

                image_path = str(payload.get("image_path") or "")
                if event_row is not None:
                    event_path = clean_optional_text(str(event_row.get("post_image_path") or ""))
                    if event_path:
                        image_path = event_path

                image_status = infer_annotation_image_status(
                    result_rows=result_rows,
                    cache_event_row=event_row,
                )

                if cache_item is None:
                    stats["cache_misses"] += 1
                else:
                    stats["cache_hits"] += 1

                if not image_path:
                    raise ValueError("missing post_image_path for annotation task")

                success, _, error_message = write_annotated_match_image(
                    annotated_run_dir=annotated_output_dir,
                    base_dir=base_dir,
                    post_id=post_id,
                    image_id=image_id,
                    image_path=image_path,
                    image_status=image_status,
                    face_rows=face_rows,
                    result_rows=result_rows,
                )
                if success:
                    stats["annotated_images_written"] += 1
                    state.mark_done(stage, task_key)
                    stats["tasks_processed"] += 1
                else:
                    state.mark_failed(
                        stage,
                        task_key,
                        "ANNOTATE_WRITE_ERROR",
                        str(error_message or "annotation write failed"),
                    )
                    stats["annotated_images_failed"] += 1
                    stats["tasks_failed"] += 1
                    if warned_failures < 3:
                        warned_failures += 1
                        print(
                            f"[warn] failed to write annotated image for {post_id}::{image_id}: "
                            f"{error_message}"
                        )
            except Exception as exc:
                state.mark_failed(stage, task_key, "ANNOTATE_TASK_ERROR", str(exc))
                stats["annotated_images_failed"] += 1
                stats["tasks_failed"] += 1
                if warned_failures < 3:
                    warned_failures += 1
                    print(
                        f"[warn] annotate task failed for {payload.get('post_id')}::"
                        f"{payload.get('image_id')}: {exc}"
                    )

            completed = (
                stats["tasks_processed"]
                + stats["tasks_skipped_done"]
                + stats["tasks_failed"]
            )
            if args.log_every_images > 0 and completed % args.log_every_images == 0:
                elapsed = time.time() - start
                speed = completed / max(elapsed, 1e-6)
                print(
                    f"[annotate-progress] {completed}/{stats['tasks_total']} "
                    f"written={stats['annotated_images_written']} "
                    f"failed={stats['annotated_images_failed']} speed={speed:.2f} task/s"
                )

    elapsed = time.time() - start
    stats["elapsed_seconds"] = elapsed
    stats["images_per_second"] = stats["annotated_images_written"] / max(elapsed, 1e-6)
    stats["task_state_counts"] = state.stage_counts(stage)
    return stats

# -----------------------------------------------------------------------------
# 运行上下文与参数校验
# -----------------------------------------------------------------------------

def compute_input_key(args: argparse.Namespace, base_dir: Path) -> str:
    if args.references_manifest_parquet:
        reference_source = {
            "kind": "references-manifest-parquet",
            "path": str(resolve_path(args.references_manifest_parquet, base_dir)),
        }
    else:
        reference_source = {
            "kind": "references-mixed",
            "references_csv": str(resolve_path(args.references_csv, base_dir))
            if args.references_csv
            else None,
            "references_root": str(resolve_path(args.references_root, base_dir))
            if args.references_root
            else None,
            "reference_image": str(resolve_path(args.reference_image, base_dir))
            if args.reference_image
            else None,
        }

    if args.post_images_manifest_parquet:
        post_source = {
            "kind": "post-images-manifest-parquet",
            "path": str(resolve_path(args.post_images_manifest_parquet, base_dir)),
        }
    elif args.post_images_csv:
        post_source = {
            "kind": "post-images-csv",
            "path": str(resolve_path(args.post_images_csv, base_dir)),
        }
    else:
        post_source = {
            "kind": "posts-root",
            "path": str(resolve_path(args.posts_root, base_dir)) if args.posts_root else None,
        }

    payload = {
        "reference_source": reference_source,
        "pairs_csv": str(resolve_path(args.pairs_csv, base_dir)) if args.pairs_csv else None,
        "max_posts": int(args.max_posts),
        "missing_ref_policy": args.missing_ref_policy,
        "missing_post_policy": args.missing_post_policy,
        "post_source": post_source,
        "model_pack": args.model_pack,
        "model_root": str(resolve_path(args.model_root, base_dir)),
    }
    return stable_hash(payload)

def compute_stage_keys(
    args: argparse.Namespace,
    base_dir: Path,
    input_key: str,
) -> Dict[str, str]:
    payload_ref = {
        "input_key": input_key,
        "reference_scope": args.reference_scope,
        "reference_cache_enabled": args.reference_cache,
        "reference_cache_root": str(resolve_path(args.reference_cache_root, base_dir)),
        "det_sizes": args.det_sizes,
        "det_mode": args.det_mode,
        "det_thresh": args.det_thresh,
        "det_thresh_fallback": args.det_thresh_fallback,
        "reference_det_thresh": args.reference_det_thresh,
        "reference_pad_ratios": args.reference_pad_ratios,
        "reference_small_side_threshold": args.reference_small_side_threshold,
        "dedupe_iou": args.dedupe_iou,
        "min_face_area_ratio": args.min_face_area_ratio,
        "max_bbox_aspect": args.max_bbox_aspect,
    }
    payload_cache = {
        "input_key": input_key,
        "det_sizes": args.det_sizes,
        "det_mode": args.det_mode,
        "det_thresh": args.det_thresh,
        "det_thresh_fallback": args.det_thresh_fallback,
        "enable_flip_pass": args.enable_flip_pass,
        "max_faces_per_image": args.max_faces_per_image,
        "dedupe_iou": args.dedupe_iou,
        "min_face_area_ratio": args.min_face_area_ratio,
        "max_bbox_aspect": args.max_bbox_aspect,
        "cache_bucket_count": args.cache_bucket_count,
        "cache_image_base_url": args.cache_image_base_url,
        "cache_image_extension": args.cache_image_extension,
        "prefetch_workers": args.prefetch_workers,
        "prefetch_inflight": args.prefetch_inflight,
        "cache_workers_per_gpu": args.cache_workers_per_gpu,
        "cache_prefetch_autoscale": args.cache_prefetch_autoscale,
        "prefetch_consume_mode": args.prefetch_consume_mode,
    }
    cache_stage_key = stable_hash(payload_cache)
    cache_input_root_for_match = (
        str(resolve_path(args.cache_input_root, base_dir))
        if args.cache_input_root
        else "__run_context_cache_root__"
    )
    payload_match = {
        "input_key": input_key,
        "cache_stage_key": cache_stage_key,
        "cache_input_root": cache_input_root_for_match,
        "reference_scope": args.reference_scope,
        "reference_agg": args.reference_agg,
        "match_threshold": args.match_threshold,
        "suspect_threshold": args.suspect_threshold,
        "emit_all_faces": args.emit_all_faces,
        "emit_post_no_images_rows": args.emit_post_no_images_rows,
        "match_ref_async_threshold": args.match_ref_async_threshold,
        "match_parallel_mode": args.match_parallel_mode,
        "match_bucket_prefetch": args.match_bucket_prefetch,
        "match_bucket_merge_min_images": args.match_bucket_merge_min_images,
        "cache_bucket_count": args.cache_bucket_count,
    }
    match_stage_key = stable_hash(payload_match)
    payload_annotate = {
        "input_key": input_key,
        "match_stage_key": match_stage_key,
        "emit_annotated_images": args.emit_annotated_images,
        "annotated_sample_rate": args.annotated_sample_rate,
        "annotated_image_root": str(resolve_path(args.annotated_image_root, base_dir))
        if args.emit_annotated_images and args.annotated_image_root
        else None,
        "cache_bucket_count": args.cache_bucket_count,
    }
    return {
        "ref_embed": stable_hash(payload_ref),
        "cache": cache_stage_key,
        "match": match_stage_key,
        "annotate": stable_hash(payload_annotate),
    }

def init_or_resume_run_context(
    args: argparse.Namespace,
    state: SQLiteStateStore,
    base_dir: Path,
    input_key: str,
) -> RunContext:
    existing_input_key = state.get_meta("input_key")
    if existing_input_key is not None and existing_input_key != input_key and args.resume:
        raise ValueError(
            "State DB input_key mismatch. Input/config changed while --resume is enabled. "
            "Use --no-resume or a different --state-db."
        )

    if existing_input_key is None:
        state.set_meta("input_key", input_key)

    context_text = state.get_meta("run_context")
    if context_text and args.resume:
        return RunContext.from_json(context_text)

    now_local = datetime.now()
    run_date = now_local.strftime("%Y%m%d")
    run_stamp = now_local.strftime("%Y%m%d_%H%M%S")

    result_root = resolve_path(args.output_root, base_dir)
    cache_root = resolve_path(args.cache_root, base_dir)

    context = RunContext(
        run_id=str(uuid.uuid4()),
        run_utc=now_utc_iso(),
        run_date=run_date,
        run_label=f"run_{run_stamp}",
        result_run_dir=str(result_root),
        cache_run_dir=str(cache_root),
    )
    state.set_meta("run_context", context.to_json())
    return context

def prepare_stage_resume(
    args: argparse.Namespace,
    state: SQLiteStateStore,
    stage: str,
    stage_key: str,
) -> bool:
    meta_key = f"stage_key:{stage}"
    existing_stage_key = state.get_meta(meta_key)

    if existing_stage_key is None:
        existing_rows = state.stage_total(stage)
        stage_reset = False
        if args.resume and existing_rows > 0:
            removed = state.reset_stage(stage)
            stage_reset = True
            print(
                f"[warn] stage '{stage}' has legacy task rows without stage_key; "
                f"reset {removed} rows"
            )
        state.set_meta(meta_key, stage_key)
        return stage_reset

    if existing_stage_key == stage_key:
        return False

    if args.resume and args.strict_stage_key:
        raise ValueError(
            f"Stage key mismatch for stage '{stage}' while --resume is enabled. "
            "Use --no-resume or disable strict-stage-key, or use a different --state-db."
        )

    removed = state.reset_stage(stage)
    state.set_meta(meta_key, stage_key)
    print(
        f"[warn] stage '{stage}' key changed; reset {removed} task rows to ensure correctness"
    )
    return True

def cleanup_run_stage_files(output_dir: Path, file_prefix: str) -> int:
    removed = 0
    output_dir.mkdir(parents=True, exist_ok=True)
    patterns = [f"{file_prefix}*.parquet", f"{file_prefix}*.parquet.tmp"]
    for pattern in patterns:
        for path in sorted(output_dir.glob(pattern), key=lambda item: item.as_posix()):
            if not path.is_file():
                continue
            try:
                path.unlink()
                removed += 1
            except OSError as exc:
                print(f"[warn] failed to remove stale file {path}: {exc}")
    if removed > 0:
        print(f"[warn] removed {removed} stale files for prefix '{file_prefix}' in {output_dir}")
    return removed

def cleanup_partitioned_cache_stage_files(cache_root: Path, file_prefix: str) -> int:
    removed = 0
    post_bucket_root = cache_root / "post_bucket"
    if not post_bucket_root.exists():
        return removed

    for bucket_dir in sorted(post_bucket_root.glob("*"), key=lambda item: item.as_posix()):
        if not bucket_dir.is_dir():
            continue
        removed += cleanup_run_stage_files(bucket_dir, file_prefix)
    return removed

def normalize_output_root_from_legacy_arg(args: argparse.Namespace) -> None:
    if not args.output_parquet:
        return
    path = Path(args.output_parquet)
    if path.suffix.lower() == ".parquet":
        args.output_root = str(path.with_suffix(""))
    else:
        args.output_root = str(path)

def normalize_args(args: argparse.Namespace) -> None:
    args.references_csv = clean_optional_text(args.references_csv)
    args.references_manifest_parquet = clean_optional_text(args.references_manifest_parquet)
    args.references_root = clean_optional_text(args.references_root)
    args.reference_image = clean_optional_text(args.reference_image)
    args.reference_id = clean_optional_text(args.reference_id)

    args.pairs_csv = clean_optional_text(args.pairs_csv)
    args.post_images_csv = clean_optional_text(args.post_images_csv)
    args.post_images_manifest_parquet = clean_optional_text(args.post_images_manifest_parquet)
    args.posts_root = clean_optional_text(args.posts_root)

    args.output_root = clean_optional_text(args.output_root)
    args.cache_root = clean_optional_text(args.cache_root)
    args.cache_detection_summary_root = clean_optional_text(args.cache_detection_summary_root)
    args.annotated_image_root = clean_optional_text(args.annotated_image_root)
    args.cache_input_root = clean_optional_text(args.cache_input_root)
    args.output_meta_json = clean_optional_text(args.output_meta_json)

    args.state_db = clean_optional_text(args.state_db)
    args.model_root = clean_optional_text(args.model_root)
    args.path_base = clean_optional_text(args.path_base) or "."
    args.reference_scope = clean_optional_text(args.reference_scope) or "active-posts"
    args.missing_ref_policy = clean_optional_text(args.missing_ref_policy) or "skip"
    args.missing_post_policy = clean_optional_text(args.missing_post_policy) or "skip"
    args.reference_cache_root = (
        clean_optional_text(args.reference_cache_root) or "output/reference_embedding_cache"
    )
    args.cache_image_base_url = clean_optional_text(args.cache_image_base_url)
    if args.cache_image_base_url:
        args.cache_image_base_url = args.cache_image_base_url.rstrip("/")
    args.cache_image_extension = (
        (clean_optional_text(args.cache_image_extension) or "webp").lower().lstrip(".")
    )

    args.gpu_device_ids = clean_optional_text(args.gpu_device_ids) or "0"
    parsed_gpu_ids = parse_int_list(args.gpu_device_ids)
    if not parsed_gpu_ids:
        parsed_gpu_ids = [0]
    args.gpu_device_ids_list = parsed_gpu_ids

    normalize_output_root_from_legacy_arg(args)

def validate_args(args: argparse.Namespace) -> None:
    if args.run_mode not in RUN_MODES:
        raise ValueError(f"Invalid run-mode: {args.run_mode}")

    if not (
        args.references_manifest_parquet
        or args.references_csv
        or args.references_root
        or args.reference_image
    ):
        raise ValueError(
            "At least one reference source is required: "
            "--references-manifest-parquet or --references-root or --references-csv or --reference-image"
        )

    if not args.pairs_csv:
        raise ValueError("pairs-csv is required")

    if not (args.post_images_manifest_parquet or args.post_images_csv or args.posts_root):
        raise ValueError(
            "One post source is required: "
            "--post-images-manifest-parquet or --post-images-csv or --posts-root"
        )

    if args.suspect_threshold > args.match_threshold:
        raise ValueError("suspect-threshold must be <= match-threshold")

    if args.det_thresh_fallback > args.det_thresh:
        raise ValueError("det-thresh-fallback should be <= det-thresh")

    if args.reference_det_thresh <= 0:
        raise ValueError("reference-det-thresh must be > 0")

    if args.reference_small_side_threshold <= 0:
        raise ValueError("reference-small-side-threshold must be > 0")

    if args.max_posts < 0:
        raise ValueError("max-posts must be >= 0")

    if args.max_retries <= 0:
        raise ValueError("max-retries must be > 0")

    if args.cache_bucket_count <= 0:
        raise ValueError("cache-bucket-count must be > 0")

    if not args.output_root:
        raise ValueError("output-root is required")

    if not args.cache_root:
        raise ValueError("cache-root is required")

    if args.emit_cache_detection_summary and not args.cache_detection_summary_root:
        raise ValueError(
            "cache-detection-summary-root is required when emit-cache-detection-summary is enabled"
        )

    if args.emit_annotated_images and not args.annotated_image_root:
        raise ValueError("annotated-image-root is required when emit-annotated-images is enabled")

    if args.annotated_sample_rate < 0 or args.annotated_sample_rate > 1:
        raise ValueError("annotated-sample-rate must be within [0, 1]")

    if not args.state_db:
        raise ValueError("state-db is required")

    if args.reference_scope not in {"active-posts", "all-pairs"}:
        raise ValueError("reference-scope must be one of: active-posts, all-pairs")

    if args.missing_ref_policy not in {"skip", "error"}:
        raise ValueError("missing-ref-policy must be one of: skip, error")

    if args.missing_post_policy not in {"skip", "emit", "error"}:
        raise ValueError("missing-post-policy must be one of: skip, emit, error")

    if args.reference_cache and not args.reference_cache_root:
        raise ValueError("reference-cache-root is required when reference cache is enabled")

    if args.prefetch_workers <= 0:
        raise ValueError("prefetch-workers must be > 0")

    if args.prefetch_inflight <= 0:
        raise ValueError("prefetch-inflight must be > 0")

    if args.cache_workers_per_gpu < 1:
        raise ValueError("cache-workers-per-gpu must be >= 1")

    if not args.cache_image_extension:
        raise ValueError("cache-image-extension must not be empty")

    if "/" in args.cache_image_extension or "\\" in args.cache_image_extension:
        raise ValueError("cache-image-extension must be a simple file extension")

    if args.cache_image_base_url and not is_http_url(args.cache_image_base_url):
        raise ValueError("cache-image-base-url must start with http:// or https://")

    if args.cache_image_base_url and requests is None:
        raise ValueError("requests is required when cache-image-base-url is set")

    if args.cache_http_timeout <= 0:
        raise ValueError("cache-http-timeout must be > 0")

    if args.cache_http_retries < 0:
        raise ValueError("cache-http-retries must be >= 0")

    if args.cache_http_backoff < 0:
        raise ValueError("cache-http-backoff must be >= 0")

    if args.match_workers <= 0:
        raise ValueError("match-workers must be > 0")

    if args.match_ref_async_threshold < 0:
        raise ValueError("match-ref-async-threshold must be >= 0")

    if args.match_bucket_merge_min_images < 0:
        raise ValueError("match-bucket-merge-min-images must be >= 0")

    if args.gpu_result_queue_size <= 0:
        raise ValueError("gpu-result-queue-size must be > 0")

    if not args.gpu_device_ids_list:
        raise ValueError("gpu-device-ids resolved to empty list")

# -----------------------------------------------------------------------------
# 命令行参数
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    cfg_inputs = CONFIG["inputs"]
    cfg_pipeline = CONFIG["pipeline"]
    cfg_output = CONFIG["output"]
    cfg_io = CONFIG["io"]
    cfg_model = CONFIG["model"]
    cfg_decision = CONFIG["decision"]

    parser = argparse.ArgumentParser(
        description="Batch face matching with cache/match stages and partitioned parquet outputs."
    )

    parser.add_argument("--run-mode", choices=sorted(RUN_MODES), default=cfg_pipeline["run_mode"])
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=cfg_pipeline["resume"],
        help="Enable resume from SQLite state",
    )
    parser.add_argument(
        "--strict-stage-key",
        action=argparse.BooleanOptionalAction,
        default=cfg_pipeline["strict_stage_key"],
        help="Fail on stage-key mismatch when resuming",
    )
    parser.add_argument(
        "--reference-scope",
        choices=["active-posts", "all-pairs"],
        default=cfg_pipeline["reference_scope"],
        help="Reference embedding scope: refs linked to active posts or all pairs",
    )
    parser.add_argument(
        "--max-posts",
        type=int,
        default=cfg_pipeline["max_posts"],
        help="Limit number of post_id loaded from pairs.csv (0 means unlimited)",
    )
    parser.add_argument(
        "--missing-ref-policy",
        choices=["skip", "error"],
        default=cfg_pipeline["missing_ref_policy"],
        help="How to handle pairs whose reference_id is missing from references input",
    )
    parser.add_argument(
        "--missing-post-policy",
        choices=["skip", "emit", "error"],
        default=cfg_pipeline["missing_post_policy"],
        help="How to handle post_id with no post images",
    )
    parser.add_argument(
        "--reference-cache",
        action=argparse.BooleanOptionalAction,
        default=cfg_pipeline["reference_cache_enabled"],
        help="Enable persistent reference embedding cache",
    )

    parser.add_argument("--path-base", default=cfg_inputs["path_base"])
    parser.add_argument("--state-db", default=cfg_pipeline["state_db"])
    parser.add_argument("--max-retries", type=int, default=cfg_pipeline["max_retries"])
    parser.add_argument(
        "--stale-running-seconds",
        type=int,
        default=cfg_pipeline["stale_running_seconds"],
    )
    parser.add_argument("--log-every-images", type=int, default=cfg_pipeline["log_every_images"])

    parser.add_argument("--references-csv", default=cfg_inputs["references_csv"])
    parser.add_argument(
        "--references-manifest-parquet",
        default=cfg_inputs["references_manifest_parquet"],
    )
    parser.add_argument("--references-root", default=cfg_inputs["references_root"])
    parser.add_argument("--reference-image", default=cfg_inputs["reference_image"])
    parser.add_argument("--reference-id", default=cfg_inputs["reference_id"])

    parser.add_argument("--pairs-csv", default=cfg_inputs["pairs_csv"])
    parser.add_argument("--post-images-csv", default=cfg_inputs["post_images_csv"])
    parser.add_argument(
        "--post-images-manifest-parquet",
        default=cfg_inputs["post_images_manifest_parquet"],
    )
    parser.add_argument("--posts-root", default=cfg_inputs["posts_root"])

    parser.add_argument("--output-root", default=cfg_output["result_root"])
    parser.add_argument("--cache-root", default=cfg_output["cache_root"])
    parser.add_argument(
        "--emit-cache-detection-summary",
        action=argparse.BooleanOptionalAction,
        default=cfg_output["emit_cache_detection_summary"],
        help="Write flattened cache detection summary parquet outputs",
    )
    parser.add_argument(
        "--cache-detection-summary-root",
        default=cfg_output["cache_detection_summary_root"],
    )
    parser.add_argument(
        "--emit-annotated-images",
        action=argparse.BooleanOptionalAction,
        default=cfg_output["emit_annotated_images"],
        help="Write annotated match images to annotated-image-root",
    )
    parser.add_argument(
        "--annotated-sample-rate",
        type=float,
        default=cfg_output["annotated_sample_rate"],
        help="Sampling rate for annotated images (0~1, stable by task_key)",
    )
    parser.add_argument("--annotated-image-root", default=cfg_output["annotated_image_root"])
    parser.add_argument("--reference-cache-root", default=cfg_output["reference_cache_root"])
    parser.add_argument("--cache-input-root", default=cfg_output["cache_input_root"])
    parser.add_argument("--output-meta-json", default=cfg_output["meta_json"])
    parser.add_argument(
        "--output-parquet",
        default=None,
        help="Legacy path. If set, uses parent/stem as output-root.",
    )
    parser.add_argument("--compression", default=cfg_output["compression"])

    parser.add_argument("--flush-rows", type=int, default=cfg_output["flush_rows"])
    parser.add_argument("--max-rows-per-file", type=int, default=cfg_output["max_rows_per_file"])
    parser.add_argument("--max-file-mb", type=int, default=cfg_output["max_file_mb"])
    parser.add_argument("--row-group-size", type=int, default=cfg_output["row_group_size"])

    parser.add_argument("--cache-flush-rows", type=int, default=cfg_output["cache_flush_rows"])
    parser.add_argument(
        "--cache-max-rows-per-file",
        type=int,
        default=cfg_output["cache_max_rows_per_file"],
    )
    parser.add_argument("--cache-max-file-mb", type=int, default=cfg_output["cache_max_file_mb"])
    parser.add_argument(
        "--cache-row-group-size",
        type=int,
        default=cfg_output["cache_row_group_size"],
    )
    parser.add_argument("--cache-bucket-count", type=int, default=cfg_output["cache_bucket_count"])
    parser.add_argument(
        "--max-open-cache-partitions",
        type=int,
        default=cfg_output["max_open_cache_partitions"],
    )

    parser.add_argument(
        "--prefetch-workers",
        type=int,
        default=cfg_io["prefetch_workers"],
        help="Cache image prefetch worker threads per GPU worker",
    )
    parser.add_argument(
        "--prefetch-inflight",
        type=int,
        default=cfg_io["prefetch_inflight"],
        help="Cache image prefetch inflight window per GPU worker",
    )
    parser.add_argument(
        "--cache-workers-per-gpu",
        type=int,
        default=cfg_io["cache_workers_per_gpu"],
        help="Number of cache workers spawned per usable GPU",
    )
    parser.add_argument(
        "--cache-prefetch-autoscale",
        action=argparse.BooleanOptionalAction,
        default=cfg_io["cache_prefetch_autoscale"],
        help="Autoscale prefetch workers/inflight by cache-workers-per-gpu",
    )
    parser.add_argument(
        "--prefetch-consume-mode",
        choices=["fifo", "as-completed"],
        default=cfg_io["prefetch_consume_mode"],
        help="How prefetched results are consumed",
    )
    parser.add_argument("--cache-image-base-url", default=cfg_io["cache_image_base_url"])
    parser.add_argument(
        "--cache-image-extension",
        default=cfg_io["cache_image_extension"],
        help="Image extension used by cache-image-base-url template (without dot)",
    )
    parser.add_argument(
        "--cache-http-timeout",
        type=float,
        default=cfg_io["cache_http_timeout"],
    )
    parser.add_argument(
        "--cache-http-retries",
        type=int,
        default=cfg_io["cache_http_retries"],
    )
    parser.add_argument(
        "--cache-http-backoff",
        type=float,
        default=cfg_io["cache_http_backoff"],
    )
    parser.add_argument("--match-workers", type=int, default=cfg_io["match_workers"])
    parser.add_argument(
        "--match-ref-async-threshold",
        type=int,
        default=cfg_io["match_ref_async_threshold"],
        help="Use async ref matching only when ref count exceeds threshold",
    )
    parser.add_argument(
        "--match-parallel-mode",
        choices=["refs", "tasks"],
        default=cfg_io["match_parallel_mode"],
        help="Parallel strategy for match stage: refs or tasks",
    )
    parser.add_argument(
        "--match-bucket-prefetch",
        action=argparse.BooleanOptionalAction,
        default=cfg_io["match_bucket_prefetch"],
        help="Prefetch next bucket-group cache map while processing current group",
    )
    parser.add_argument(
        "--match-bucket-merge-min-images",
        type=int,
        default=cfg_io["match_bucket_merge_min_images"],
        help="Merge adjacent buckets until image tasks reach this threshold (0 disables)",
    )
    parser.add_argument("--gpu-device-ids", default=cfg_io["gpu_device_ids"])
    parser.add_argument(
        "--gpu-task-split",
        choices=["post-hash", "round-robin"],
        default=cfg_io["gpu_task_split"],
    )
    parser.add_argument(
        "--gpu-result-queue-size",
        type=int,
        default=cfg_io["gpu_result_queue_size"],
    )

    parser.add_argument("--model-pack", default=cfg_model["model_pack"])
    parser.add_argument("--model-root", default=cfg_model["model_root"])
    parser.add_argument("--det-sizes", default=cfg_model["det_sizes"])
    parser.add_argument("--det-mode", choices=["fast", "recall"], default=cfg_model["det_mode"])
    parser.add_argument("--det-thresh", type=float, default=cfg_model["det_thresh"])
    parser.add_argument(
        "--det-thresh-fallback", type=float, default=cfg_model["det_thresh_fallback"]
    )
    parser.add_argument(
        "--enable-flip-pass",
        action=argparse.BooleanOptionalAction,
        default=cfg_model["enable_flip_pass"],
    )
    parser.add_argument("--max-faces-per-image", type=int, default=cfg_model["max_faces_per_image"])
    parser.add_argument("--dedupe-iou", type=float, default=cfg_model["dedupe_iou"])
    parser.add_argument(
        "--min-face-area-ratio", type=float, default=cfg_model["min_face_area_ratio"]
    )
    parser.add_argument("--max-bbox-aspect", type=float, default=cfg_model["max_bbox_aspect"])
    parser.add_argument(
        "--reference-det-thresh", type=float, default=cfg_model["reference_det_thresh"]
    )
    parser.add_argument("--reference-pad-ratios", default=cfg_model["reference_pad_ratios"])
    parser.add_argument(
        "--reference-small-side-threshold",
        type=int,
        default=cfg_model["reference_small_side_threshold"],
    )
    parser.add_argument(
        "--reference-agg",
        choices=["max", "mean"],
        default=cfg_model["reference_agg"],
    )

    parser.add_argument("--match-threshold", type=float, default=cfg_decision["match_threshold"])
    parser.add_argument(
        "--suspect-threshold", type=float, default=cfg_decision["suspect_threshold"]
    )
    parser.add_argument(
        "--emit-all-faces",
        action=argparse.BooleanOptionalAction,
        default=cfg_decision["emit_all_faces"],
    )
    parser.add_argument(
        "--emit-post-no-images-rows",
        action=argparse.BooleanOptionalAction,
        default=cfg_decision["emit_post_no_images_rows"],
        help="Emit per-reference POST_NO_IMAGES rows when post has no images",
    )

    return parser.parse_args()

# -----------------------------------------------------------------------------
# 元信息
# -----------------------------------------------------------------------------

def build_meta(
    args: argparse.Namespace,
    run_ctx: RunContext,
    paths: dict,
    stats: dict,
) -> dict:
    return {
        "run": {
            "run_id": run_ctx.run_id,
            "run_utc": run_ctx.run_utc,
            "run_date": run_ctx.run_date,
            "run_label": run_ctx.run_label,
            "result_run_dir": run_ctx.result_run_dir,
            "cache_run_dir": run_ctx.cache_run_dir,
        },
        "mode": args.run_mode,
        "paths": paths,
        "config": {
            "references_csv": args.references_csv,
            "references_manifest_parquet": args.references_manifest_parquet,
            "references_root": args.references_root,
            "pairs_csv": args.pairs_csv,
            "max_posts": args.max_posts,
            "missing_ref_policy": args.missing_ref_policy,
            "missing_post_policy": args.missing_post_policy,
            "post_images_csv": args.post_images_csv,
            "post_images_manifest_parquet": args.post_images_manifest_parquet,
            "posts_root": args.posts_root,
            "model_pack": args.model_pack,
            "model_root": args.model_root,
            "det_sizes": args.det_sizes,
            "det_mode": args.det_mode,
            "det_thresh": args.det_thresh,
            "det_thresh_fallback": args.det_thresh_fallback,
            "reference_det_thresh": args.reference_det_thresh,
            "reference_pad_ratios": args.reference_pad_ratios,
            "reference_small_side_threshold": args.reference_small_side_threshold,
            "reference_agg": args.reference_agg,
            "enable_flip_pass": args.enable_flip_pass,
            "max_faces_per_image": args.max_faces_per_image,
            "dedupe_iou": args.dedupe_iou,
            "min_face_area_ratio": args.min_face_area_ratio,
            "max_bbox_aspect": args.max_bbox_aspect,
            "match_threshold": args.match_threshold,
            "suspect_threshold": args.suspect_threshold,
            "emit_all_faces": args.emit_all_faces,
            "emit_post_no_images_rows": args.emit_post_no_images_rows,
            "emit_cache_detection_summary": args.emit_cache_detection_summary,
            "cache_detection_summary_root": args.cache_detection_summary_root,
            "emit_annotated_images": args.emit_annotated_images,
            "annotated_sample_rate": args.annotated_sample_rate,
            "annotated_image_root": args.annotated_image_root,
            "resume": args.resume,
            "strict_stage_key": args.strict_stage_key,
            "reference_scope": args.reference_scope,
            "reference_cache_enabled": args.reference_cache,
            "reference_cache_root": args.reference_cache_root,
            "state_db": args.state_db,
            "cache_bucket_count": args.cache_bucket_count,
            "prefetch_workers": args.prefetch_workers,
            "prefetch_inflight": args.prefetch_inflight,
            "cache_workers_per_gpu": args.cache_workers_per_gpu,
            "cache_workers_per_gpu_effective": (stats.get("cache") or {}).get(
                "cache_workers_per_gpu_effective"
            ),
            "cache_prefetch_autoscale": args.cache_prefetch_autoscale,
            "prefetch_consume_mode": args.prefetch_consume_mode,
            "cache_image_base_url": args.cache_image_base_url,
            "cache_image_extension": args.cache_image_extension,
            "cache_http_timeout": args.cache_http_timeout,
            "cache_http_retries": args.cache_http_retries,
            "cache_http_backoff": args.cache_http_backoff,
            "match_workers": args.match_workers,
            "match_ref_async_threshold": args.match_ref_async_threshold,
            "match_parallel_mode": args.match_parallel_mode,
            "match_bucket_prefetch": args.match_bucket_prefetch,
            "match_bucket_merge_min_images": args.match_bucket_merge_min_images,
            "cache_prefetch_workers_effective": (stats.get("cache") or {}).get(
                "prefetch_workers_effective_per_worker"
            ),
            "cache_prefetch_inflight_effective": (stats.get("cache") or {}).get(
                "prefetch_inflight_effective_per_worker"
            ),
            "gpu_device_ids": args.gpu_device_ids_list,
            "gpu_task_split": args.gpu_task_split,
            "gpu_result_queue_size": args.gpu_result_queue_size,
        },
        "stats": stats,
    }

# -----------------------------------------------------------------------------
# 主流程
# -----------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    normalize_args(args)
    validate_args(args)

    base_dir = Path(args.path_base).resolve()

    if pa is None or pq is None:
        raise RuntimeError("pyarrow not installed. Please run: pip install pyarrow")

    args.model_root = str(resolve_path(args.model_root, base_dir))
    args.reference_cache_root = str(resolve_path(args.reference_cache_root, base_dir))
    args.reference_pad_ratios = parse_float_list(args.reference_pad_ratios)

    det_sizes = parse_det_sizes(args.det_sizes)
    detect_passes = build_detect_passes(
        det_sizes=det_sizes,
        det_thresh=args.det_thresh,
        det_thresh_fallback=args.det_thresh_fallback,
        enable_flip=args.enable_flip_pass,
    )

    references = load_references(args, base_dir)
    post_to_refs, pair_count, duplicate_pairs = load_pairs(args.pairs_csv)
    if not post_to_refs:
        raise ValueError("No valid pairs loaded from pairs CSV")

    raw_posts_in_pairs = len(post_to_refs)
    raw_pair_count = pair_count
    limited_posts = 0
    limited_pairs = 0
    if args.max_posts > 0 and raw_posts_in_pairs > args.max_posts:
        selected_post_ids = sorted(post_to_refs.keys())[: args.max_posts]
        post_to_refs = {post_id: post_to_refs[post_id] for post_id in selected_post_ids}
        pair_count = sum(len(refs) for refs in post_to_refs.values())
        limited_posts = raw_posts_in_pairs - len(post_to_refs)
        limited_pairs = raw_pair_count - pair_count
        print(
            "[warn] max-posts is enabled; "
            f"keep first {len(post_to_refs)} post_id by lexical order, "
            f"drop {limited_posts} posts and {limited_pairs} pairs"
        )

    missing_ref_ids = sorted(
        {
            reference_id
            for refs in post_to_refs.values()
            for reference_id in refs
            if reference_id not in references
        }
    )
    missing_ref_pairs_dropped = 0
    missing_ref_posts_dropped = 0
    if missing_ref_ids:
        if args.missing_ref_policy == "error":
            raise ValueError(
                "pairs CSV references not found in references input: "
                f"{missing_ref_ids[:10]}"
            )

        filtered_post_to_refs: Dict[str, List[str]] = {}
        for post_id, refs in post_to_refs.items():
            kept_refs = [reference_id for reference_id in refs if reference_id in references]
            missing_ref_pairs_dropped += max(len(refs) - len(kept_refs), 0)
            if kept_refs:
                filtered_post_to_refs[post_id] = kept_refs
            else:
                missing_ref_posts_dropped += 1

        post_to_refs = filtered_post_to_refs
        pair_count = sum(len(refs) for refs in post_to_refs.values())
        print(
            "[warn] missing references detected; "
            f"policy=skip dropped_ref_ids={len(missing_ref_ids)} "
            f"dropped_pairs={missing_ref_pairs_dropped} dropped_posts={missing_ref_posts_dropped}"
        )
        if not post_to_refs:
            raise ValueError(
                "No pairs remain after applying missing-ref-policy=skip; "
                "please check references input"
            )

    target_post_ids = set(post_to_refs.keys())
    if args.post_images_manifest_parquet:
        if args.post_images_csv or args.posts_root:
            print(
                "[warn] post-images-manifest-parquet is set; "
                "skip post-images-csv/posts-root sources"
            )
        post_images = load_post_images_from_manifest(
            args.post_images_manifest_parquet,
            base_dir,
            target_post_ids,
        )
    elif args.post_images_csv:
        post_images = load_post_images_from_csv(args.post_images_csv, target_post_ids)
    else:
        post_images = load_post_images_from_root(args.posts_root, target_post_ids)

    missing_post_ids = sorted(
        post_id
        for post_id in post_to_refs.keys()
        if not post_images.get(post_id)
    )
    missing_post_pairs_dropped = 0
    if missing_post_ids:
        if args.missing_post_policy == "error":
            raise ValueError(
                "post images not found for post_id in pairs: "
                f"{missing_post_ids[:10]}"
            )

        if args.missing_post_policy == "skip":
            missing_post_id_set = set(missing_post_ids)
            missing_post_pairs_dropped = sum(
                len(post_to_refs.get(post_id, [])) for post_id in missing_post_ids
            )
            post_to_refs = {
                post_id: refs
                for post_id, refs in post_to_refs.items()
                if post_id not in missing_post_id_set
            }
            pair_count = sum(len(refs) for refs in post_to_refs.values())
            print(
                "[warn] missing post images detected; "
                f"policy=skip dropped_posts={len(missing_post_ids)} "
                f"dropped_pairs={missing_post_pairs_dropped}"
            )
            if not post_to_refs:
                raise ValueError(
                    "No pairs remain after applying missing-post-policy=skip; "
                    "please check post images input"
                )
        else:
            print(
                "[warn] missing post images detected; "
                f"policy=emit missing_posts={len(missing_post_ids)}"
            )

    reference_image_total = sum(len(paths) for paths in references.values())

    if args.reference_scope == "active-posts":
        scoped_post_ids = sorted(
            post_id
            for post_id, images in post_images.items()
            if images
        )
    else:
        scoped_post_ids = sorted(post_to_refs.keys())

    needed_reference_ids = sorted(
        {
            reference_id
            for post_id in scoped_post_ids
            for reference_id in post_to_refs.get(post_id, [])
        }
    )
    references_for_embedding = {
        reference_id: references[reference_id]
        for reference_id in needed_reference_ids
        if reference_id in references
    }
    scoped_reference_image_total = sum(
        len(paths) for paths in references_for_embedding.values()
    )

    image_tasks = build_image_tasks(post_to_refs, post_images)

    state_path = resolve_path(args.state_db, base_dir)
    state = SQLiteStateStore(state_path)

    if not args.resume:
        state.reset()

    input_key = compute_input_key(args, base_dir)
    stage_keys = compute_stage_keys(args, base_dir, input_key)
    run_ctx = init_or_resume_run_context(args, state, base_dir, input_key)

    cache_detection_summary_dir: Optional[Path] = None
    if args.emit_cache_detection_summary:
        cache_summary_root = resolve_path(args.cache_detection_summary_root, base_dir)
        cache_detection_summary_dir = cache_summary_root
        cache_detection_summary_dir.mkdir(parents=True, exist_ok=True)

    annotated_run_dir: Optional[Path] = None
    if args.emit_annotated_images:
        annotated_root = resolve_path(args.annotated_image_root, base_dir)
        annotated_run_dir = annotated_root
        annotated_run_dir.mkdir(parents=True, exist_ok=True)
        if args.annotated_sample_rate <= 0.0:
            print(
                "[warn] emit-annotated-images is enabled but annotated-sample-rate <= 0; "
                "no annotated images will be written"
            )
        if args.run_mode == "cache-post-faces":
            print(
                "[warn] emit-annotated-images is enabled but run-mode=cache-post-faces "
                "does not produce match result overlays"
            )

    print("=" * 80)
    print("Batch Face Match")
    print("=" * 80)
    print(f"Run mode: {args.run_mode}")
    print(f"Resume: {args.resume}")
    print(f"Input key: {input_key}")
    print(f"State DB: {state_path}")
    print(f"Run id: {run_ctx.run_id}")
    print(f"Run date: {run_ctx.run_date}")
    print(f"Result output: {run_ctx.result_run_dir}")
    print(f"Cache output: {run_ctx.cache_run_dir}")
    print(f"Cache detection summary: enabled={args.emit_cache_detection_summary}")
    if cache_detection_summary_dir is not None:
        print(f"Cache detection summary output: {cache_detection_summary_dir}")
    print(
        "Annotated images: "
        f"enabled={args.emit_annotated_images} sample_rate={args.annotated_sample_rate}"
    )
    if annotated_run_dir is not None:
        print(f"Annotated output: {annotated_run_dir}")
    if args.references_manifest_parquet:
        print(f"References source: manifest ({args.references_manifest_parquet})")
    else:
        print("References source: csv/root/image")
    if args.post_images_manifest_parquet:
        print(f"Post source: manifest ({args.post_images_manifest_parquet})")
    elif args.post_images_csv:
        print(f"Post source: csv ({args.post_images_csv})")
    else:
        print(f"Post source: root ({args.posts_root})")
    print(f"References (people): {len(references)}")
    print(f"Reference images: {reference_image_total}")
    print(
        "Reference scope: "
        f"{args.reference_scope} (people={len(references_for_embedding)}, images={scoped_reference_image_total})"
    )
    print(f"Missing ref policy: {args.missing_ref_policy}")
    print(f"Missing post policy: {args.missing_post_policy}")
    max_posts_text = str(args.max_posts) if args.max_posts > 0 else "unlimited"
    print(f"Max posts: {max_posts_text}")
    print(f"Pairs (unique): {pair_count}")
    if limited_posts > 0:
        print(
            "Pairs limit applied: "
            f"raw_posts={raw_posts_in_pairs}, kept_posts={len(post_to_refs)}, "
            f"raw_pairs={raw_pair_count}, kept_pairs={pair_count}"
        )
    print(f"Pairs (duplicate removed): {duplicate_pairs}")
    if missing_ref_ids:
        print(
            "Missing refs handling: "
            f"missing_ref_ids={len(missing_ref_ids)} dropped_pairs={missing_ref_pairs_dropped} "
            f"dropped_posts={missing_ref_posts_dropped}"
        )
    if missing_post_ids:
        print(
            "Missing posts handling: "
            f"missing_posts={len(missing_post_ids)} dropped_pairs={missing_post_pairs_dropped}"
        )
    print(f"Posts in pairs: {len(post_to_refs)}")
    print(f"Image tasks: {len(image_tasks)}")
    print(f"Model root: {args.model_root}")
    print(f"GPU devices: {args.gpu_device_ids_list}")
    print(f"GPU split strategy: {args.gpu_task_split}")
    print(f"Reference aggregation: {args.reference_agg}")
    if args.cache_image_base_url:
        print(
            "Cache image URL template: "
            f"{args.cache_image_base_url}/{{post_id}}/{{image_name}}.{args.cache_image_extension}"
        )
    else:
        print("Cache image source: task image_path (local path or URL)")
    print(
        "Cache prefetch (per worker): "
        f"workers={args.prefetch_workers} inflight={args.prefetch_inflight} "
        f"consume_mode={args.prefetch_consume_mode} "
        f"workers_per_gpu={args.cache_workers_per_gpu} autoscale={args.cache_prefetch_autoscale}"
    )
    print(f"Match ref async threshold: {args.match_ref_async_threshold}")
    print(
        "Match parallel mode: "
        f"{args.match_parallel_mode} "
        f"(bucket_prefetch={args.match_bucket_prefetch}, "
        f"bucket_merge_min_images={args.match_bucket_merge_min_images})"
    )
    if args.cache_image_base_url:
        print(
            "Cache HTTP settings: "
            f"timeout={args.cache_http_timeout}s retries={args.cache_http_retries} "
            f"backoff={args.cache_http_backoff}"
        )

    pass_desc = [
        f"{p.name}@{p.input_size[0]}x{p.input_size[1]}:thr={p.det_thresh}:flip={p.flip}"
        for p in detect_passes
    ]
    print(f"Detect passes ({len(detect_passes)}):")
    for line in pass_desc:
        print(f"  - {line}")

    reference_infos: Dict[str, ReferenceInfo] = {}
    reference_cache_stats: Dict[str, int] = {}
    reference_embed_stats: Optional[dict] = None
    if args.run_mode in {"full", "match-from-cache"}:
        prepare_stage_resume(
            args=args,
            state=state,
            stage="ref_embed",
            stage_key=stage_keys["ref_embed"],
        )

        reference_profile_signature = build_reference_profile_signature(
            args=args,
            detect_passes=detect_passes,
        )
        reference_cache = ReferenceEmbeddingCache(
            root=Path(args.reference_cache_root),
            enabled=bool(args.reference_cache),
            profile_signature=reference_profile_signature,
            model_pack=args.model_pack,
        )

        if references_for_embedding:
            reference_infos, reference_embed_stats = run_reference_embed_stage(
                args=args,
                references=references_for_embedding,
                base_dir=base_dir,
                detect_passes=detect_passes,
                reference_cache=reference_cache,
            )
        else:
            print("[warn] No references selected for embedding in current scope")
            reference_embed_stats = {
                "references_total": 0,
                "references_processed": 0,
                "references_ok": 0,
                "references_failed": 0,
                "reference_images_total": 0,
                "reference_images_scanned": 0,
                "reference_images_ready": 0,
                "worker_count": 0,
                "worker_init_failures": 0,
                "providers_available": [str(item) for item in ort.get_available_providers()],
                "gpu_requested": list(args.gpu_device_ids_list),
                "gpu_usable": [],
                "gpu_skipped": [],
                "gpu_worker_assignments": {},
                "gpu_worker_processed_refs": {},
                "gpu_worker_processed_images": {},
                "status_counts": {},
                "elapsed_seconds": 0.0,
                "references_per_second": 0.0,
                "images_per_second": 0.0,
            }

        reference_cache_stats = reference_cache.snapshot_stats()
        if args.reference_cache:
            print(
                "Reference cache stats: "
                f"hits={reference_cache_stats.get('hits', 0)} "
                f"misses={reference_cache_stats.get('misses', 0)} "
                f"writes={reference_cache_stats.get('writes', 0)}"
            )
        if reference_embed_stats is not None:
            reference_embed_stats["reference_cache"] = dict(reference_cache_stats)

        ok_references = sum(1 for item in reference_infos.values() if item.status == "OK")
        ready_reference_images = sum(item.valid_count for item in reference_infos.values())
        if reference_embed_stats is not None:
            print(
                "ref_embed done: "
                f"refs={reference_embed_stats.get('references_processed', 0)} "
                f"images={reference_embed_stats.get('reference_images_scanned', 0)} "
                f"ref_speed={reference_embed_stats.get('references_per_second', 0.0):.2f} ref/s "
                f"img_speed={reference_embed_stats.get('images_per_second', 0.0):.2f} img/s"
            )
            print(f"Ref status counts: {reference_embed_stats.get('status_counts', {})}")
        print(
            f"Reference embeddings ready (people): "
            f"{ok_references}/{len(references_for_embedding)}"
        )
        print(
            f"Reference embeddings ready (images): "
            f"{ready_reference_images}/{scoped_reference_image_total}"
        )

    stats = {
        "run_id": run_ctx.run_id,
        "run_utc": run_ctx.run_utc,
        "input_key": input_key,
        "stage_keys": stage_keys,
        "references_total": len(references),
        "reference_images_total": reference_image_total,
        "references_scoped_total": len(references_for_embedding),
        "reference_images_scoped_total": scoped_reference_image_total,
        "pairs_total": pair_count,
        "missing_ref_ids_total": len(missing_ref_ids),
        "missing_ref_pairs_dropped": missing_ref_pairs_dropped,
        "missing_ref_posts_dropped": missing_ref_posts_dropped,
        "missing_post_ids_total": len(missing_post_ids),
        "missing_post_pairs_dropped": missing_post_pairs_dropped,
        "tasks_total": len(image_tasks),
        "reference_cache": reference_cache_stats,
        "ref_embed": reference_embed_stats,
        "cache": None,
        "cache_detection_summary": None,
        "match": None,
        "annotate": None,
    }

    cache_input_root_for_match: Optional[Path] = None
    cache_file_prefix_filter_for_match: Optional[str] = None
    cache_run_id_filter_for_match: Optional[str] = None

    try:
        if args.run_mode in {"full", "cache-post-faces"}:
            cache_stage_reset = prepare_stage_resume(
                args=args,
                state=state,
                stage="cache",
                stage_key=stage_keys["cache"],
            )
            if cache_stage_reset:
                cleanup_partitioned_cache_stage_files(
                    cache_root=Path(run_ctx.cache_run_dir),
                    file_prefix=f"cache_{run_ctx.run_label}",
                )
            print("-" * 80)
            print("Stage: cache-post-faces")
            print(f"[DEBUG] Starting cache stage with {len(image_tasks)} image tasks")
            cache_stats = run_cache_stage(
                args=args,
                run_ctx=run_ctx,
                state=state,
                base_dir=base_dir,
                detect_passes=detect_passes,
                tasks=image_tasks,
            )
            stats["cache"] = cache_stats
            print(
                "cache done: "
                f"images={cache_stats['images_processed']} rows={cache_stats['rows_written']} "
                f"speed={cache_stats['images_per_second']:.2f} img/s"
            )
            print(f"[DEBUG] Cache stage stats: {cache_stats['task_state_counts']}")

            if cache_detection_summary_dir is not None:
                print("-" * 80)
                print("Stage: cache-detection-summary")
                cleanup_run_stage_files(
                    output_dir=cache_detection_summary_dir,
                    file_prefix=f"cache_detection_{run_ctx.run_label}",
                )
                cache_detection_summary_stats = run_cache_detection_summary_stage(
                    args=args,
                    run_ctx=run_ctx,
                    cache_root=Path(run_ctx.cache_run_dir),
                    summary_output_root=cache_detection_summary_dir,
                    file_prefix_filter=f"cache_{run_ctx.run_label}",
                    expected_run_id=run_ctx.run_id,
                )
                stats["cache_detection_summary"] = cache_detection_summary_stats
                print(
                    "cache-detection-summary done: "
                    f"rows={cache_detection_summary_stats['rows_written']} "
                    f"images={cache_detection_summary_stats['image_rows_written']} "
                    f"faces={cache_detection_summary_stats['face_rows_written']} "
                    f"speed={cache_detection_summary_stats['rows_per_second']:.2f} row/s"
                )

        if args.run_mode in {"full", "match-from-cache"}:
            match_stage_reset = prepare_stage_resume(
                args=args,
                state=state,
                stage="match",
                stage_key=stage_keys["match"],
            )
            print("-" * 80)
            print("Stage: match-from-cache")
            print(f"[DEBUG] Posts to process: {len(post_to_refs)}")
            print(f"[DEBUG] References loaded: {len(reference_infos)}")

            if args.cache_input_root:
                cache_input_root = resolve_path(args.cache_input_root, base_dir)
            else:
                cache_input_root = Path(run_ctx.cache_run_dir)

            cache_file_prefix_filter = None
            cache_run_id_filter = None
            # full 模式下本次先写 cache 再 match。为避免 flat 根目录下多 run 混读，
            # 默认只读取当前 run 生成的 cache 文件。
            if (
                args.run_mode == "full"
                and cache_input_root.resolve() == Path(run_ctx.cache_run_dir).resolve()
            ):
                cache_file_prefix_filter = f"cache_{run_ctx.run_label}"
                cache_run_id_filter = run_ctx.run_id

            print(f"[DEBUG] Cache input root: {cache_input_root}")
            if not cache_input_root.exists():
                raise FileNotFoundError(
                    f"cache input root not found: {cache_input_root}. "
                    "Run cache-post-faces first or set --cache-input-root"
                )

            if match_stage_reset:
                cleanup_run_stage_files(
                    output_dir=Path(run_ctx.result_run_dir),
                    file_prefix=f"match_{run_ctx.run_label}",
                )

            cache_input_root_for_match = cache_input_root
            cache_file_prefix_filter_for_match = cache_file_prefix_filter
            cache_run_id_filter_for_match = cache_run_id_filter

            match_stats = run_match_stage(
                args=args,
                run_ctx=run_ctx,
                state=state,
                base_dir=base_dir,
                model_pack=args.model_pack,
                references_raw=references,
                reference_infos=reference_infos,
                post_to_refs=post_to_refs,
                post_images=post_images,
                cache_input_root=cache_input_root,
                cache_file_prefix_filter=cache_file_prefix_filter,
                cache_run_id_filter=cache_run_id_filter,
            )
            stats["match"] = match_stats
            print(
                "match done: "
                f"images={match_stats['images_processed']} rows={match_stats['rows_written']} "
                f"speed={match_stats['images_per_second']:.2f} img/s"
            )
            print(f"Decision counts: {match_stats['decision_counts']}")
            print(f"[DEBUG] Match stage stats: {match_stats['task_state_counts']}")

            if annotated_run_dir is not None:
                if args.annotated_sample_rate <= 0.0:
                    print(
                        "[DEBUG] annotate stage skipped: annotated-sample-rate <= 0"
                    )
                    stats["annotate"] = {
                        "recovered_running": 0,
                        "tasks_total": 0,
                        "tasks_eligible": 0,
                        "tasks_sampled": 0,
                        "tasks_skipped_by_sample": 0,
                        "tasks_skipped_done": 0,
                        "tasks_processed": 0,
                        "tasks_failed": 0,
                        "cache_hits": 0,
                        "cache_misses": 0,
                        "annotated_images_written": 0,
                        "annotated_images_failed": 0,
                        "elapsed_seconds": 0.0,
                        "images_per_second": 0.0,
                        "task_state_counts": state.stage_counts("annotate"),
                    }
                else:
                    prepare_stage_resume(
                        args=args,
                        state=state,
                        stage="annotate",
                        stage_key=stage_keys["annotate"],
                    )
                    print("-" * 80)
                    print("Stage: annotate")
                    annotation_stats = run_annotation_stage(
                        args=args,
                        run_ctx=run_ctx,
                        state=state,
                        base_dir=base_dir,
                        annotated_output_dir=annotated_run_dir,
                        cache_input_root=cache_input_root_for_match,
                        result_file_prefix_filter=f"match_{run_ctx.run_label}",
                        result_run_id_filter=run_ctx.run_id,
                        cache_file_prefix_filter=cache_file_prefix_filter_for_match,
                        cache_run_id_filter=cache_run_id_filter_for_match,
                    )
                    stats["annotate"] = annotation_stats
                    print(
                        "annotate done: "
                        f"eligible={annotation_stats.get('tasks_eligible', 0)} "
                        f"sampled={annotation_stats.get('tasks_sampled', 0)} "
                        f"written={annotation_stats.get('annotated_images_written', 0)} "
                        f"failed={annotation_stats.get('annotated_images_failed', 0)} "
                        f"speed={annotation_stats.get('images_per_second', 0.0):.2f} img/s"
                    )
                    print(f"[DEBUG] Annotate stage stats: {annotation_stats['task_state_counts']}")
    finally:
        state.close()

    print("-" * 80)
    print("Done")
    if stats.get("cache"):
        print(f"Cache output: {run_ctx.cache_run_dir}")
    if stats.get("cache_detection_summary"):
        print(
            "Cache detection summary output: "
            f"{stats['cache_detection_summary'].get('summary_output_root')}"
        )
    if stats.get("match"):
        print(f"Result output: {run_ctx.result_run_dir}")
        if annotated_run_dir is not None:
            print(f"Annotated output: {annotated_run_dir}")
    print("-" * 80)

    if args.output_meta_json:
        meta_path = resolve_path(args.output_meta_json, base_dir)
    else:
        meta_path = Path(run_ctx.result_run_dir) / "run_meta.json"
    meta_path.parent.mkdir(parents=True, exist_ok=True)

    meta = build_meta(
        args=args,
        run_ctx=run_ctx,
        paths={
            "state_db": str(resolve_path(args.state_db, base_dir)),
            "result_run_dir": run_ctx.result_run_dir,
            "cache_run_dir": run_ctx.cache_run_dir,
            "references_manifest_parquet": str(
                resolve_path(args.references_manifest_parquet, base_dir)
            )
            if args.references_manifest_parquet
            else None,
            "post_images_manifest_parquet": str(
                resolve_path(args.post_images_manifest_parquet, base_dir)
            )
            if args.post_images_manifest_parquet
            else None,
            "reference_cache_root": args.reference_cache_root,
            "cache_input_root": str(resolve_path(args.cache_input_root, base_dir))
            if args.cache_input_root
            else run_ctx.cache_run_dir,
            "cache_detection_summary_dir": str(cache_detection_summary_dir)
            if cache_detection_summary_dir is not None
            else None,
            "annotated_image_run_dir": str(annotated_run_dir)
            if annotated_run_dir is not None
            else None,
        },
        stats=stats,
    )
    with open(meta_path, "w", encoding="utf-8") as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=2)
    print(f"Output meta json: {meta_path}")

if __name__ == "__main__":
    main()
