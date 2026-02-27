# InsightFace 批量人脸匹配（单机多卡版）

面向大规模数据的人脸匹配工作区，核心脚本为 `batch_face_match.py`。

当前主链路是：

1. `ref_embed`：参考图 embedding 预处理（支持缓存、可多卡）。
2. `cache-post-faces`：对 post 图做人脸检测+embedding，写入 cache parquet。
3. `cache-detection-summary`（可开关）：将 cache 分桶结果汇总为扁平 parquet。
4. `match-from-cache`：离线读取 cache 与 references 做匹配。
5. `annotate`（可开关）：独立阶段生成标注图，不阻塞主匹配吞吐。

## 项目能力

- 一人多参考图（`reference_id/person_id` 可对应多张参考图）
- 单 post 多图检测与匹配，支持单机多 GPU 分片
- `full` / `cache-post-faces` / `match-from-cache` 三种运行模式
- SQLite 状态库断点续跑（`input_key + stage_key`）
- Parquet 分桶/滚动写出与运行元数据记录
- cache 阶段支持 URL 模板取图：`--cache-image-base-url` + `--cache-image-extension`

## 最小快速开始

1. 安装依赖（Python 3.10，GPU 或 CPU 版本按需）。
2. 准备输入：references、`pairs.csv`、post 输入（CSV/manifest/目录）。
3. 先小样本跑 `full`，确认输出与日志后再扩容。

示例：

```bash
python batch_face_match.py \
  --run-mode full \
  --references-csv docs/examples/references.csv \
  --post-images-csv docs/examples/post_images.csv \
  --pairs-csv docs/examples/pairs.csv \
  --output-root output/match_results \
  --cache-root output/post_face_cache \
  --state-db output/runtime_state.sqlite3
```

## 运行模式建议

- 大批量主模式（推荐）：关闭标注图输出，仅跑主链路。
  - 默认即 `--no-emit-annotated-images`（当前配置里是关闭）。
- 小批量验证模式：开启标注图。
  - `--emit-annotated-images --annotated-sample-rate 1.0`
- 如只需要检测结果汇总，可保留 `cache-detection-summary`；若追求极致吞吐可关：
  - `--no-emit-cache-detection-summary`

## 输出文件一览

- 匹配结果（行级 decision + 选中脸 bbox）：
  - `output/match_results/match_<run_label>_part_*.parquet`
- cache 原始检测结果（分桶，含 image/face 两类行）：
  - `output/post_face_cache/post_bucket/<bucket>/cache_<run_label>_part_*.parquet`
- cache 检测汇总（扁平 parquet，便于直接统计/复用）：
  - `output/cache_detection_summary/cache_detection_<run_label>_part_*.parquet`
  - 说明：包含 `row_type=image/face`、`det_face_count`、bbox 等，去掉 embedding 列。
- 标注图（开启 annotate 时）：
  - `output/match_annotated_images/*`
- 运行元数据（配置快照 + 各阶段 stats）：
  - `output/match_run_meta.json`
- 断点状态库：
  - `output/runtime_state.sqlite3`

## 数据要求（重点）

- `pairs.csv` 必须有：`post_id` + (`person_id` 或 `reference_id`)
- `references.csv` 必须有：(`reference_id` 或 `person_id`) + (`reference_image_path` 或 `image_path`)
- `post_images.csv` 必须有：`post_id` + `image_path`，`image_id` 推荐显式提供
- URL 模式下，`post_id::image_id` 必须在每个 post 内唯一；若同 key 对应不同 `image_path` 会报错
- references 阶段当前仍是本地路径读取，不是 URL 模式

## URL 模式示例

仅缓存阶段（从 URL 拉取 post 图像）：

```bash
python batch_face_match.py \
  --run-mode cache-post-faces \
  --references-csv input/references.csv \
  --pairs-csv input/pairs.csv \
  --post-images-csv input/post_images.csv \
  --cache-image-base-url https://cdn.example.com \
  --cache-image-extension webp \
  --cache-http-timeout 8 \
  --cache-http-retries 3 \
  --cache-http-backoff 0.5
```

## 常用命令

- 环境冒烟：`python test_insightface.py`
- 仅缓存：`python batch_face_match.py --run-mode cache-post-faces`
- 仅匹配：`python batch_face_match.py --run-mode match-from-cache`
- 全流程：`python batch_face_match.py --run-mode full`
- 关闭检出汇总：`python batch_face_match.py --no-emit-cache-detection-summary`
- 开启全量标注：`python batch_face_match.py --emit-annotated-images --annotated-sample-rate 1.0`
- 生成 pairs/manifest：`python extract_pairs_from_parquet.py ...`
- URL 输入辅助生成：`python build_url_inputs_from_metadata.py ...`

## 文档导航

- 配置参数总览：`docs/batch_face_match_config.md`
- links parquet 转输入：`docs/extract_pairs_from_parquet_config.md`
- URL 模式详解：`docs/url_mode_usage_guide.md`
- 脚本优化与阶段记录：`docs/script_optimization_exploration.md`
- 架构说明：`docs/architecture_report.md`
