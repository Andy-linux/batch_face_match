# InsightFace 批量人脸匹配（单机多卡版）

面向大规模数据的人脸匹配工作区，核心是 `batch_face_match.py` 的两阶段流水线：先缓存 post 人脸特征，再离线匹配。

## 项目能力

- 一人多参考图（`reference_id/person_id` 对应多张参考图）
- 单 post 多图检测与匹配，支持单机多 GPU 分片
- `full` / `cache-post-faces` / `match-from-cache` 三种运行模式
- SQLite 状态库断点续跑、幂等执行
- Parquet 分区滚动写出与运行元数据记录
- cache 阶段支持 URL 模板取图：`--cache-image-base-url` + `--cache-image-extension`

## 最小快速开始

1. 安装依赖（Python 3.10，GPU 或 CPU 版本按需）。
2. 准备输入三件套：references、`pairs.csv`、post 输入（CSV/manifest/目录）。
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

## 数据要求（重点）

- `pairs.csv` 必须有：`post_id` + (`person_id` 或 `reference_id`)
- `references.csv` 必须有：(`reference_id` 或 `person_id`) + (`reference_image_path` 或 `image_path`)
- `post_images.csv` 必须有：`post_id` + `image_path`，`image_id` 推荐显式提供
- URL 模式下，`post_id::image_id` 必须在每个 post 内唯一；若同 key 对应不同 `image_path` 会报错
- references 阶段当前仍是本地路径读取，不是 URL 模式

## URL 模式快速开始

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
- 生成 pairs/manifest：`python extract_pairs_from_parquet.py ...`
- URL 输入辅助生成：`python build_url_inputs_from_metadata.py ...`

## 文档导航

- 配置参数总览：`docs/batch_face_match_config.md`
- links parquet 转输入：`docs/extract_pairs_from_parquet_config.md`
- URL 模式详解：`docs/url_mode_usage_guide.md`
- 项目状态与排障记录：`docs/project_status_2026_02_25.md`
- 架构说明：`docs/architecture_report.md`
