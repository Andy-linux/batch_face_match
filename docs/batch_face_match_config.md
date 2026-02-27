# `batch_face_match.py` 配置区（`CONFIG`）说明

本文说明 `batch_face_match.py` 顶部 **Config Zone** 的 `CONFIG = {...}` 各配置项含义、与 CLI 参数的对应关系，以及常见配置示例。

> 推荐做法：生产跑批用 **CLI 参数**（可审计、可复现）；临时/本地跑通可以直接改 `CONFIG` 默认值后执行 `python batch_face_match.py`。

---

## 0) 直接运行前必改（`python batch_face_match.py`）

按当前脚本默认推荐的 **manifest 模式**，至少确认这 6 项：

- `inputs.references_manifest_parquet`
- `inputs.post_images_manifest_parquet`
- `inputs.pairs_csv`
- `output.result_root`
- `output.cache_root`
- `pipeline.state_db`

如果你不走 manifest 模式：

- 把 `inputs.references_manifest_parquet = None`
- 把 `inputs.post_images_manifest_parquet = None`
- 再改 `inputs.references_root` / `inputs.references_csv` / `inputs.posts_root` / `inputs.post_images_csv`

---

## 1) 配置优先级（`CONFIG` vs CLI）

- `CONFIG`：给 CLI 参数提供默认值（见 `parse_args()` 里 `default=...`）。
- CLI：你在命令行显式传入的参数，会覆盖 `CONFIG` 的默认值。
- 脚本不读取 JSON/YAML 配置文件：所谓“配置区”就是直接改 `CONFIG` 这个 Python 字典。

---

## 2) 路径与相对路径的解析规则（重要）

- 脚本内部有 `resolve_path(path_text, base_dir)`：当路径不是绝对路径时，会按 `base_dir = Path(--path-base).resolve()` 拼接并解析。
- **会使用 `--path-base` 的地方（相对路径会按它解析）**：
  - `--state-db`、`--output-root`、`--cache-root`、`--cache-input-root`、`--model-root`
  - `--references-manifest-parquet`、`--post-images-manifest-parquet`
  - `post_images.csv` 里的 `image_path`（图片路径在读图时会 `resolve_path(..., base_dir)`）
  - `references_root`（目录会 `resolve_path(..., base_dir)`）
- **不会自动按 `--path-base` 解析的地方（建议写绝对路径，或确保当前工作目录正确）**：
  - `--references-csv`、`--pairs-csv`、`--post-images-csv` 这些 **CSV 文件本身的路径**
  - `--posts-root`（扫描目录时用的是 `Path(posts_root).resolve()`，按当前工作目录解析相对路径）

如果你不想踩坑：要么全写绝对路径；要么固定从仓库根目录运行并把 `--path-base .` 保持默认。

---

## 3) 配置项说明（按 `CONFIG` 分组）

下面每个配置项都给出：

- `CONFIG` 路径（你改配置区时改这里）
- 对应 CLI 参数（你用命令行覆盖时用这里）
- 作用与建议

### 3.1 `inputs`

| `CONFIG` 路径 | CLI 参数 | 说明 |
|---|---|---|
| `inputs.references_manifest_parquet` | `--references-manifest-parquet` | 参考图路径清单 Parquet（可选）。列要求：`reference_id/person_id` + `reference_image_path/image_path`。设置后会优先使用 manifest，并跳过 `references_csv/references_root/reference_image`。 |
| `inputs.references_csv` | `--references-csv` | 参考图清单 CSV（可选）。列名要求：`reference_id/person_id` + `reference_image_path/image_path`。与 `references_root`/`reference_image` 会合并去重。 |
| `inputs.references_root` | `--references-root` | 参考图根目录（可选）。目录结构：`<root>/<reference_id>/*.jpg`（支持递归子目录）。 |
| `inputs.reference_image` | `--reference-image` | 单张参考图（可选）。通常用于快速单人跑通。 |
| `inputs.reference_id` | `--reference-id` | 与 `--reference-image` 配套（可选）。不填则用图片文件名 stem 作为 `reference_id`。 |
| `inputs.pairs_csv` | `--pairs-csv` | 关联表 CSV（必填）。列名要求：`post_id` + `reference_id/person_id`。只会对关联表里的 `(reference_id, post_id)` 做匹配。 |
| `inputs.post_images_manifest_parquet` | `--post-images-manifest-parquet` | post 图片路径清单 Parquet（可选）。列要求：`post_id` + `post_image_path/image_path`，可选 `post_image_id`。设置后优先使用 manifest，不再遍历 `posts_root`。 |
| `inputs.post_images_csv` | `--post-images-csv` | post 图片清单 CSV（可选）。列名要求：`post_id,image_path`；可选列：`image_id`（不填则用文件名）。 |
| `inputs.posts_root` | `--posts-root` | post 图片根目录（可选）。目录结构：`<root>/<post_id>/*.(jpg/png/...)`（递归扫描）。 |
| `inputs.path_base` | `--path-base` | 路径基准目录（默认 `.`）。影响一部分相对路径解析（见上文“路径规则”）。 |

必选关系（见 `validate_args()`）：

- 参考图来源至少给一个：`--references-manifest-parquet` / `--references-root` / `--references-csv` / `--reference-image`
- post 图片来源至少给一个：`--post-images-manifest-parquet` / `--posts-root` / `--post-images-csv`

---

### 3.2 `pipeline`

| `CONFIG` 路径 | CLI 参数 | 说明 |
|---|---|---|
| `pipeline.run_mode` | `--run-mode` | 运行模式：`full`（cache+match；若开启标注则追加 annotate 阶段） / `cache-post-faces`（只缓存） / `match-from-cache`（只匹配；若开启标注则追加 annotate 阶段）。 |
| `pipeline.resume` | `--resume / --no-resume` | 是否断点续跑（默认开启）。状态存在 SQLite（`--state-db`）。 |
| `pipeline.strict_stage_key` | `--strict-stage-key / --no-strict-stage-key` | 当某个 stage 的关键配置变化时，是否直接报错（开启）或自动清空该 stage 状态后继续（关闭，默认）。 |
| `pipeline.reference_scope` | `--reference-scope` | 参考图预处理范围：`active-posts`（只处理当前有图片的 post 关联到的人）/ `all-pairs`（处理 pairs 里所有人）。 |
| `pipeline.reference_cache_enabled` | `--reference-cache / --no-reference-cache` | 是否启用参考图 embedding 磁盘缓存（`.npz`）。 |
| `pipeline.state_db` | `--state-db` | 任务状态库路径（SQLite WAL）。同一 `state_db` + `--resume` 会继续同一次 run 的输出目录。 |
| `pipeline.max_retries` | `--max-retries` | 单个任务最大尝试次数（失败达到上限会被跳过）。 |
| `pipeline.stale_running_seconds` | `--stale-running-seconds` | 将“卡住的 running 任务”回收为 pending 的时间阈值（秒）。 |
| `pipeline.log_every_images` | `--log-every-images` | 每处理 N 张图片打印一次进度（0/负数表示不打印）。 |

关于 `--resume` 的三个关键点：

1. 脚本会计算一个全局 `input_key`（输入源与模型路径等的哈希）。当 `--resume` 且 `state_db` 里已有 `input_key` 时，如果不一致会报错，提示用 `--no-resume` 或换 `--state-db`。
2. 每个阶段（`ref_embed`/`cache`/`match`/`annotate`）还有独立 `stage_key`。若 `stage_key` 变化：
   - `strict_stage_key=true`：直接报错。
   - `strict_stage_key=false`：自动清空该阶段 task_state，再按新配置重跑该阶段。
3. `state_db` 里会保存 `run_context`（包含本次 run 的输出目录）。当 `--resume` 打开时，会继续写到旧的输出目录（即使你改了 `--output-root/--cache-root`，也不会生效）。

---

### 3.3 `output`

| `CONFIG` 路径 | CLI 参数 | 说明 |
|---|---|---|
| `output.result_root` | `--output-root` | 匹配结果根目录。实际写入目录为：`<output-root>/match_run_<timestamp>_part_xxxxxx.parquet`（同目录滚动文件）。 |
| `output.cache_root` | `--cache-root` | post 人脸缓存根目录。实际写入目录为：`<cache-root>/post_bucket/<bucket>/cache_run_<timestamp>_part_xxxxxx.parquet`。 |
| `output.emit_cache_detection_summary` | `--emit-cache-detection-summary / --no-emit-cache-detection-summary` | 是否输出 cache 检测汇总（扁平 parquet，便于直接查询/统计）。 |
| `output.cache_detection_summary_root` | `--cache-detection-summary-root` | cache 检测汇总输出目录。输出文件前缀：`cache_detection_<run_label>_part_xxxxxx.parquet`。 |
| `output.annotated_image_root` | `--annotated-image-root` | 标注图输出根目录。启用 `--emit-annotated-images` 后由独立 `annotate` 阶段写入该目录（扁平文件名，不保留原路径层级）。 |
| `output.emit_annotated_images` | `--emit-annotated-images / --no-emit-annotated-images` | 是否启用标注图阶段。关闭时仅执行 cache+match 主链路，吞吐不受标注 I/O 影响。 |
| `output.reference_cache_root` | `--reference-cache-root` | 参考图 embedding 缓存目录（`--reference-cache` 开启时生效）。 |
| `output.cache_input_root` | `--cache-input-root` | `match-from-cache` 读缓存用的目录。为空则默认读取当前 run 的 `cache_run_dir`。 |
| `output.meta_json` | `--output-meta-json` | 运行元信息 JSON 输出路径。若传空/`none`，则落到 `result_run_dir/run_meta.json`。 |
| `output.compression` | `--compression` | Parquet 压缩算法（例如 `zstd`/`snappy`/`gzip`）。 |
| `output.flush_rows` | `--flush-rows` | 结果写出：缓冲累计到多少行触发一次 `write_table()`。 |
| `output.max_rows_per_file` | `--max-rows-per-file` | 结果写出：单文件行数达到阈值后滚动到下一个 part 文件。 |
| `output.max_file_mb` | `--max-file-mb` | 结果写出：按写入表的 `nbytes` 估算达到阈值后滚动（近似值，不等同于最终 parquet 文件大小）。 |
| `output.row_group_size` | `--row-group-size` | 结果写出：Parquet row group 大小。 |
| `output.cache_flush_rows` | `--cache-flush-rows` | 缓存写出：缓冲触发阈值（对应 cache parquet）。 |
| `output.cache_max_rows_per_file` | `--cache-max-rows-per-file` | 缓存写出：单文件最大行数。 |
| `output.cache_max_file_mb` | `--cache-max-file-mb` | 缓存写出：单文件最大（估算）大小。 |
| `output.cache_row_group_size` | `--cache-row-group-size` | 缓存写出：row group 大小。 |
| `output.cache_bucket_count` | `--cache-bucket-count` | 缓存分桶数量（目录 `post_bucket/0000..`）。缓存与匹配必须一致；也会影响相关 stage 的 `stage_key`。 |
| `output.max_open_cache_partitions` | `--max-open-cache-partitions` | 缓存分桶写入时，最多同时打开多少个分桶 writer（超出会 LRU 关闭）。 |

---

### 3.4 `io`

> 当前默认并发值按“每 GPU worker”粒度设置：
> `prefetch_workers=32`、`prefetch_inflight=64`、`match_workers=48`、`gpu_result_queue_size=512`。
> `prefetch_*` 是每个 cache worker 的值，总并发约为 `worker_count * prefetch_workers`。

| `CONFIG` 路径 | CLI 参数 | 说明 |
|---|---|---|
| `io.prefetch_workers` | `--prefetch-workers` | cache 阶段每个 GPU worker 的读图预取线程数（本地读图或 URL 下载+解码）。 |
| `io.prefetch_inflight` | `--prefetch-inflight` | cache 阶段每个 GPU worker 的有界 in-flight 预取窗口（背压控制）。 |
| `io.cache_image_base_url` | `--cache-image-base-url` | 可选 URL 模板前缀；开启后 cache 读图按 `{base_url}/{post_id}/{image_name}.{ext}` 构建 URL。 |
| `io.cache_image_extension` | `--cache-image-extension` | URL 模板模式下使用的图片扩展名（默认 `webp`，不带点）。 |
| `io.cache_http_timeout` | `--cache-http-timeout` | URL 下载超时（秒）。 |
| `io.cache_http_retries` | `--cache-http-retries` | URL 下载重试次数（网络失败/5xx/429）。 |
| `io.cache_http_backoff` | `--cache-http-backoff` | URL 下载重试退避系数。 |
| `io.match_workers` | `--match-workers` | match 阶段对同一 post 图片的多个 reference 并行计算的线程数（>1 才启线程池）。 |
| `io.gpu_device_ids` | `--gpu-device-ids` | 候选 GPU id 列表（逗号分隔，如 `0,1,2,3`）。脚本会逐个 probe，初始化失败会跳过；都不可用则自动 CPU。 |
| `io.gpu_task_split` | `--gpu-task-split` | 任务分片策略：`post-hash`（推荐：同一 post 尽量落同一 worker） / `round-robin`。 |
| `io.gpu_result_queue_size` | `--gpu-result-queue-size` | cache worker -> 主线程写盘的有界队列大小（过小会阻塞 worker，过大占内存）。 |

---

### 3.5 `model`

| `CONFIG` 路径 | CLI 参数 | 说明 |
|---|---|---|
| `model.model_pack` | `--model-pack` | InsightFace 模型包名（如 `buffalo_l`）。 |
| `model.model_root` | `--model-root` | 模型下载/缓存根目录（相对路径会按 `--path-base` 解析）。 |
| `model.det_sizes` | `--det-sizes` | 检测输入尺寸列表（逗号分隔）。支持 `640` 或 `640x640`。用于多 pass 检测策略。 |
| `model.det_mode` | `--det-mode` | `fast`：先跑 base pass，有结果则不跑后续；无结果才补跑。`recall`：跑全量 passes。 |
| `model.det_thresh` | `--det-thresh` | base pass 的检测阈值。 |
| `model.det_thresh_fallback` | `--det-thresh-fallback` | 低阈值/多尺度 pass 的阈值（要求 `<= det_thresh`）。 |
| `model.enable_flip_pass` | `--enable-flip-pass / --no-enable-flip-pass` | 是否启用水平翻转的额外检测 passes（更慢但可能提升召回）。 |
| `model.max_faces_per_image` | `--max-faces-per-image` | 传给检测器的 `max_num`（限制每张图最多返回的人脸数）。 |
| `model.dedupe_iou` | `--dedupe-iou` | 多 pass 合并后按 IoU 去重阈值（越小去重越激进）。 |
| `model.min_face_area_ratio` | `--min-face-area-ratio` | 过滤过小人脸：`bbox_area / image_area` 小于该值会丢弃。 |
| `model.max_bbox_aspect` | `--max-bbox-aspect` | 过滤异常长宽比 bbox：`max(w/h, h/w)` 大于该值会丢弃。 |
| `model.reference_det_thresh` | `--reference-det-thresh` | 参考图检测失败时的“更低阈值”回退检测阈值（必须 >0）。 |
| `model.reference_pad_ratios` | `--reference-pad-ratios` | 参考图小图回退策略：失败后按比例加黑边再检测（逗号分隔 float，必须 >0）。 |
| `model.reference_small_side_threshold` | `--reference-small-side-threshold` | 只有当参考图 `min(h,w) <= 阈值` 时才会启用“加黑边”回退。 |
| `model.reference_agg` | `--reference-agg` | 一人多参考图的相似度聚合：`max`（取最大）/ `mean`（取均值）。 |

---

### 3.6 `decision`

| `CONFIG` 路径 | CLI 参数 | 说明 |
|---|---|---|
| `decision.match_threshold` | `--match-threshold` | 相似度阈值（cosine similarity）：`>= match_threshold` 判为 `MATCH`。 |
| `decision.suspect_threshold` | `--suspect-threshold` | `>= suspect_threshold` 且 `< match_threshold` 判为 `MAYBE`（要求 `suspect_threshold <= match_threshold`）。 |
| `decision.emit_all_faces` | `--emit-all-faces / --no-emit-all-faces` | 是否对每张 post 图输出“全部人脸”的结果行；否则只取“最相似的一张脸”。 |
| `decision.emit_post_no_images_rows` | `--emit-post-no-images-rows / --no-emit-post-no-images-rows` | 当 post 没有图片时，是否按 reference 输出 `POST_NO_IMAGES` 结果行。关闭可显著减少无效输出行。 |

---

## 4) 常用配置示例

### 4.1 直接改 `CONFIG`（最省事的“按配置区跑”）

1) 打开 `batch_face_match.py` 顶部 `CONFIG`，把路径改成你机器上的路径，例如（Windows 示例，manifest 模式）：

```python
CONFIG["inputs"]["references_manifest_parquet"] = "input/ref_images_manifest.parquet"
CONFIG["inputs"]["post_images_manifest_parquet"] = "input/post_images_manifest.parquet"
CONFIG["inputs"]["pairs_csv"] = "input/pairs.csv"
CONFIG["inputs"]["references_root"] = None
CONFIG["inputs"]["posts_root"] = None

CONFIG["output"]["result_root"] = "output/match_results"
CONFIG["output"]["cache_root"] = "output/post_face_cache"

CONFIG["pipeline"]["state_db"] = "output/runtime_state.sqlite3"
CONFIG["io"]["gpu_device_ids"] = "0"  # 单卡
```

2) 在仓库根目录执行：

```bash
python batch_face_match.py
```

---

### 4.2 用 CLI 覆盖（推荐：更清晰、更可复现）

```bash
python batch_face_match.py ^
  --run-mode full ^
  --references-root input/ref_people ^
  --posts-root input/post ^
  --pairs-csv input/pairs.csv ^
  --output-root output/match_results ^
  --cache-root output/post_face_cache ^
  --state-db output/runtime_state.sqlite3 ^
  --gpu-device-ids 0 ^
  --gpu-task-split post-hash ^
  --det-mode recall ^
  --det-sizes 640x640,960x960,1280x1280 ^
  --det-thresh 0.35 ^
  --det-thresh-fallback 0.15 ^
  --reference-agg max ^
  --enable-flip-pass
```

> 上面用的是 Windows `cmd` 风格换行（`^`）。如果你在 PowerShell 里运行，请用反引号 `` ` `` 换行。

---

### 4.3 分两次跑（先缓存、后匹配）

1) 先缓存：

```bash
python batch_face_match.py --run-mode cache-post-faces
```

2) 再匹配（默认会复用同一 `state_db` 记录的 cache 目录）：

```bash
python batch_face_match.py --run-mode match-from-cache
```

`match-from-cache` 机制说明：

- 只读 cache parquet，不执行检测/embedding。
- flat 布局下同一 `cache-root` 可积累多次运行文件；读取逻辑按“新文件优先 + 同图去重”。
- `full` 模式内（先 cache 后 match）默认只读取本次 run 的 cache，避免历史缓存混入。
- 若你显式传 `--cache-input-root` 指向某个历史 cache 目录，则会按该目录内容进行复用匹配。

---

## 5) 常见报错与对应配置检查

- `suspect-threshold must be <= match-threshold`：调低 `suspect_threshold` 或调高 `match_threshold`。
- `det-thresh-fallback should be <= det-thresh`：确保 `det_thresh_fallback <= det_thresh`。
- `references root not found / posts root not found`：检查 `references_root/posts_root` 路径（以及你运行脚本的当前目录）。
- `references manifest parquet not found / post images manifest parquet not found`：检查 `inputs.references_manifest_parquet`、`inputs.post_images_manifest_parquet` 路径。
- `State DB input_key mismatch ... while --resume`：你改了输入源或模型路径等关键输入，还在用旧的 `--state-db` + `--resume`。解决：`--no-resume` 或换一个新的 `--state-db`。
- `Stage key mismatch ... while --resume`：你改了某个阶段关键参数且开启了 `--strict-stage-key`。解决：`--no-strict-stage-key` 让脚本自动清空该阶段状态，或换新的 `--state-db`。
- 仅跑 `match-from-cache` 时提示 `cache input root not found`：要么先跑过 `cache-post-faces`，要么正确设置 `--cache-input-root`。
