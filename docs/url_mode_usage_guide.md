# URL 模式使用指南（batch_face_match）

本文聚焦 `batch_face_match.py` 在 cache 阶段的 URL 取图模式，强调输入准备、命令写法和常见坑位。

## 1. 输入要求：需要哪些文件，为什么

即使启用 URL 模式，主流程输入关系仍然是：

- references 输入（本地路径）
- `pairs.csv`
- post 输入（`post_images.csv` 或 post manifest parquet，或 `posts_root`）

原因：

- `pairs.csv` 决定匹配关系边界（哪些人和哪些 post 需要计算）。
- post 输入提供 `post_id` + `image_id/image_path`，用于生成 cache 任务键 `task_key=post_id::image_id`。
- references 用于 ref_embed 与 match，当前仍是本地路径读取，不走 URL。

## 2. 输入 Schema（精确到列名）

### 2.1 `references.csv`

必须包含：

- ID 列二选一：`reference_id` 或 `person_id`
- 路径列二选一：`reference_image_path` 或 `image_path`

示例：

```csv
reference_id,reference_image_path
alice,input/ref_people/alice/a1.jpg
alice,input/ref_people/alice/a2.jpg
bob,input/ref_people/bob/b1.jpg
```

### 2.2 `pairs.csv`

必须包含：

- ID 列二选一：`person_id` 或 `reference_id`
- `post_id`

示例：

```csv
person_id,post_id
alice,post_1001
alice,post_1002
bob,post_1001
```

### 2.3 `post_images.csv`

必须包含：

- `post_id`
- `image_path`

可选但强烈建议：

- `image_id`（若缺失，默认从 `image_path` 推导；URL 时取路径文件名）

示例（URL 模式推荐显式 `image_id`）：

```csv
post_id,image_id,image_path
post_1001,0.webp,https://cdn.example.com/post_1001/0.webp
post_1001,1.webp,https://cdn.example.com/post_1001/1.webp
post_1002,0.webp,https://cdn.example.com/post_1002/0.webp
```

### 2.4 post manifest parquet

必须包含：

- `post_id`
- 路径列二选一：`post_image_path` 或 `image_path`

可选：

- `post_image_id`（缺失时同样会从路径推导）

逻辑等价列示例：

- `post_id`, `post_image_id`, `post_image_path`

## 3. 两条推荐的上游生成路径

### 路径 A：`extract_pairs_from_parquet.py`（现有稳定流程）

适用：你有 links parquet（如 model_name <-> post_id 映射），并且 ref/post 有本地目录。

可一次产出：

- `pairs.csv`
- `ref_images_manifest.parquet`（可选）
- `post_images_manifest.parquet`（可选）

命令示例：

```bash
python extract_pairs_from_parquet.py \
  --links-parquet input/model_post_links.parquet \
  --ref-root input/ref_people \
  --post-root input/post \
  --output-pairs-csv input/pairs.csv \
  --output-ref-manifest-parquet input/ref_images_manifest.parquet \
  --output-post-manifest-parquet input/post_images_manifest.parquet \
  --manifest-scope pair-targeted \
  --output-report-json output/extract_report.json
```

### 路径 B：metadata 驱动流程（可选 helper）

适用：post 图主要通过 URL 访问，且上游有 metadata parquet（含 `post_id`、下载数量、models）。

可用可选辅助脚本：`build_url_inputs_from_metadata.py`，生成：

- `pairs.csv`
- `post_images.csv`
- `post_images_manifest.parquet`（可选）

命令示例：

```bash
python build_url_inputs_from_metadata.py \
  --metadata-parquet input/post_metadata.parquet \
  --post-id-column post_id \
  --downloaded-count-column downloaded_count \
  --models-column models \
  --output-pairs-csv input/pairs.csv \
  --output-post-images-csv input/post_images.csv \
  --output-post-manifest-parquet input/post_images_manifest.parquet \
  --cache-image-base-url https://cdn.example.com \
  --image-extension webp \
  --pairs-id-column person_id
```

## 4. 运行命令示例

### 4.1 仅缓存阶段（URL 模式）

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
  --cache-http-backoff 0.5 \
  --prefetch-workers 6 \
  --prefetch-inflight 16 \
  --cache-root output/post_face_cache \
  --output-root output/match_results \
  --state-db output/runtime_state.sqlite3
```

### 4.2 仅匹配阶段（复用缓存）

```bash
python batch_face_match.py \
  --run-mode match-from-cache \
  --references-csv input/references.csv \
  --pairs-csv input/pairs.csv \
  --post-images-csv input/post_images.csv \
  --cache-root output/post_face_cache \
  --output-root output/match_results \
  --state-db output/runtime_state.sqlite3
```

### 4.3 全流程（full + URL 模板）

```bash
python batch_face_match.py \
  --run-mode full \
  --references-manifest-parquet input/ref_images_manifest.parquet \
  --pairs-csv input/pairs.csv \
  --post-images-manifest-parquet input/post_images_manifest.parquet \
  --cache-image-base-url https://cdn.example.com \
  --cache-image-extension webp \
  --cache-http-timeout 8 \
  --cache-http-retries 3 \
  --cache-http-backoff 0.5 \
  --prefetch-workers 6 \
  --prefetch-inflight 16 \
  --gpu-device-ids 0,1 \
  --gpu-task-split post-hash \
  --cache-root output/post_face_cache \
  --output-root output/match_results \
  --state-db output/runtime_state.sqlite3
```

## 5. 常见错误与修复

### 错误 1：`Duplicate post_id::image_id keys found with different image_path values`

含义：同一个 post 内，`image_id` 被复用到不同路径，任务键冲突。

修复：

- 保证每个 post 下 `image_id` 唯一。
- 若上游没给 `image_id`，确认 URL 路径文件名不会重复冲突。

### 错误 2：URL 模式下拉不到图（大量 `IMAGE_READ_ERROR`）

修复：

- 检查 URL 模板是否正确：`{base_url}/{post_id}/{image_name}.{ext}`。
- 适当增大 `--cache-http-timeout`。
- 调整 `--cache-http-retries` 与 `--cache-http-backoff`。
- 检查服务端限流、鉴权、404 比例。

### 错误 3：误以为 references 也支持 URL

现状：references 阶段仍是本地路径读取。

修复：

- 确保 `references.csv` 或 reference manifest 中是本机可读路径。

### 错误 4：只准备了 post_images，没准备 pairs

现状：`pairs.csv` 仍是必须输入，用于定义匹配关系范围。

修复：

- 先从上游生成/校验 `pairs.csv`，再执行 batch。

### 错误 5：`image_id` 缺失导致结果不符合预期

现状：缺失时默认从 `image_path` 推导（URL 取路径文件名）。

修复：

- 在 `post_images.csv`/manifest 中显式提供稳定 `image_id`，避免上游 URL 命名变化影响任务键。

## 6. 最佳实践（URL 模式）

- 优先使用 `pairs + manifest`，减少每次遍历目录/重建输入的 IO 成本。
- 对 `post_id::image_id` 做上游唯一性校验，尽量在运行前失败。
- 大任务保留 `state-db` 与 `run_meta.json`，用于断点续跑和问题回放。
- 先用小样本验证 URL 模板与重试参数，再扩大到全量任务。
