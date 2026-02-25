# InsightFace 批量识别雏形架构说明（工作区版）

## 1. 当前改造目标

基于你提出的使用方式，本工作区当前版本的目标是：

1. 在不替换核心框架（InsightFace）的前提下，提高侧脸/复杂构图的人脸检出率。
2. 从“输出标注图”切换到“结构化结果输出（Parquet）”，适配千万级图片批处理。
3. 支持“人物（每人 1~N 张参考图）与 post”的多对多关系，并按 `reference_id + post_id` 去重。
4. 接收三类输入：参考图输入、post 图片输入、参考图和 post 的关联表。

---

## 2. 输入数据规范

### 2.1 参考图输入（支持多来源）

方式 A：`references.csv`

- 必需字段（兼容别名）：
  - `reference_id` 或 `person_id`
  - `reference_image_path` 或 `image_path`
- 同一个 `reference_id` 可以出现多行，表示该人物有多张参考图。

方式 B：`references_root` 目录

- 目录结构约定：`references_root/<reference_id>/*.jpg`
- 每个子目录名作为 `reference_id`，目录内可放 1 张到多张参考图。

方式 C：单张参考图参数

- `--reference-image` + 可选 `--reference-id`

示例：`docs/examples/references.csv`

### 2.2 参考图-post 关联表 `pairs.csv`

必需字段（兼容别名）：

- `reference_id` 或 `person_id`
- `post_id`

行为约定：

- 相同 `reference_id + post_id` 会自动去重。
- 同一 `post_id` 允许关联多个人物。
- 同一人物允许有多张参考图。

示例：`docs/examples/pairs.csv`

### 2.3 post 图片输入（二选一）

方式 A：`post_images.csv`

必需字段：

- `post_id`
- `image_path`

可选字段：

- `image_id`（不提供时默认取文件名）

示例：`docs/examples/post_images.csv`

方式 B：`posts_root` 目录

- 目录结构约定为 `posts_root/<post_id>/*.jpg`
- 脚本会自动扫描并按首层目录名作为 `post_id`

---

## 3. 检测与识别流程（`batch_face_match.py`）

### 3.1 人脸检测增强策略（用于缓解侧脸漏检）

脚本实现了多策略检测：

1. `base`：基础检测尺寸 + 常规阈值
2. `base_low`：基础检测尺寸 + 低阈值（仅当 fallback 阈值更低时启用）
3. `scale_n`：更大检测尺寸重试（默认包含 `960x960`）
4. `*_flip`：可选水平翻转检测（`--enable-flip-pass`）

检测后处理：

- IoU 去重（NMS 风格）
- 几何过滤（最小面积比例、极端长宽比过滤）
- 再做 embedding 提取和相似度比对

### 3.2 多对多关系执行策略

- 先读取去重后的 `reference_id + post_id` 对。
- 以 post 图片为中心做一次检测，再与该 post 关联的多个人物复用检测结果做比对。
- 同一人物若有多张参考图，会对每张待检人脸计算多参考图相似度并做聚合。
- 默认聚合策略为 `max`（可通过 `--reference-agg` 切到 `mean`）。
- 避免同一张 post 图片因多人/多参考图重复跑检测。

---

## 4. 输出结果（Parquet）

当前版本改为多文件滚动写入，输出根目录由 `--output-root` 指定。

- 目录结构（安全符号，无 `=`）：`<output-root>/match_run_<timestamp>_part_000001.parquet`
- 运行中持续 flush 和切分，不会在任务末尾一次性大写入。

核心字段包括：

- 跟踪字段：`run_id`, `run_utc`, `pair_id`, `reference_id`, `post_id`, `post_image_id`
- 参考图字段：`reference_image_path`, `reference_status`, `reference_det_score`, `reference_image_count`, `reference_valid_count`
- 检测字段：`det_face_count`, `det_score`, `detect_pass`, `detect_size`, `detect_flip`
- bbox 字段：
  - 像素坐标：`bbox_x1`, `bbox_y1`, `bbox_x2`, `bbox_y2`
  - 归一化坐标：`bbox_x1_norm`, `bbox_y1_norm`, `bbox_x2_norm`, `bbox_y2_norm`
- 判别字段：`similarity`, `similarity_agg_mode`, `best_reference_image_path`, `best_reference_det_score`, `decision`
- 姿态字段：`pose_roll_deg`, `pose_yaw_proxy`, `pose_pitch_proxy`, `pose_bucket`
- 阈值与错误字段：`match_threshold`, `suspect_threshold`, `error_code`, `error_message`

`decision` 典型取值：

- `MATCH`
- `MAYBE`
- `NO_MATCH`
- `NO_FACE`
- `REFERENCE_INVALID`
- `IMAGE_READ_ERROR`
- `POST_NO_IMAGES`

缓存阶段（`cache-post-faces`）会写独立 cache parquet：

- 目录结构：`<cache-root>/post_bucket/<bucket>/cache_run_<timestamp>_part_xxxxxx.parquet`
- 每张 post 图至少 1 行 `row_type=image`，检测到人脸时额外写多行 `row_type=face`
- `row_type=face` 行包含 embedding 和姿态字段，用于离线匹配

标注图（`--emit-annotated-images`）当前为扁平输出：

- 写入目录：`<annotated-image-root>/`
- 文件名：`<post+image+hash>.jpg`（不保留原始目录层级，避免同名覆盖）

---

## 5. 两阶段与运行模式

脚本支持三种模式（`--run-mode`）：

1. `full`：先跑缓存阶段，再跑离线匹配阶段（默认）
2. `cache-post-faces`：仅缓存 post 人脸检测/embedding
3. `match-from-cache`：只读 cache 做离线匹配

`match-from-cache` 在 flat cache 布局下的读取策略：

- 按 parquet 文件名倒序读取（新文件优先）
- 对同一 `(post_id, post_image_id)` 只取首个命中，避免多 run 叠加
- 在 `full` 模式中，match 阶段默认只消费本次 run 的 cache 文件

状态管理：

- 使用 SQLite(WAL) 状态库（`--state-db`）记录任务状态
- 默认 `--resume` 开启，可断点续跑
- 任务失败会按 `--max-retries` 重试，超过后标记失败继续跑其他任务
- 支持单机多卡：按任务先分片到 GPU，再并行执行，避免运行中抢占同一任务

---

## 6. 运行方式

依赖补充（当前工作区）：

```bash
pip install pyarrow
```

### 6.1 一键按配置区跑（推荐）

```bash
python batch_face_match.py
```

说明：

- 直接读取脚本顶部 `CONFIG` 配置区
- 适合固定批处理任务

### 6.2 人物目录 + post 根目录（CLI 覆盖示例）

```bash
python batch_face_match.py \
  --run-mode full \
  --references-root input/ref_people \
  --posts-root input/post \
  --pairs-csv input/pairs.csv \
  --output-root output/match_results \
  --cache-root output/post_face_cache \
  --state-db output/runtime_state.sqlite3 \
  --gpu-device-ids 0,1,2,3 \
  --gpu-task-split post-hash \
  --det-mode recall \
  --det-sizes 640x640,960x960,1280x1280 \
  --det-thresh 0.35 \
  --det-thresh-fallback 0.15 \
  --reference-agg max \
  --enable-flip-pass
```

### 6.3 只跑缓存阶段

```bash
python batch_face_match.py \
  --run-mode cache-post-faces
```

### 6.4 只跑离线匹配阶段

```bash
python batch_face_match.py --run-mode match-from-cache
```

### 6.5 兼容旧参数 `--output-parquet`

仍可传旧参数，脚本会自动把文件路径转换为目录根（取 stem）。

例如：

```bash
python batch_face_match.py --output-parquet output/match_results.parquet
```

实际会写到：`output/match_results/...`

### 6.6 多 GPU 运行说明（单机多卡）

- `--gpu-device-ids`：指定可用卡列表（例如 `0,1,2,3`）
- `--gpu-task-split`：任务分片策略，默认 `post-hash`
- `--gpu-result-queue-size`：多 GPU worker 到写线程的有界队列容量

行为约定：

- 启动时先按分片策略把任务批量分配到指定 GPU（预分配）
- 每个 GPU worker 独立模型实例，不共享推理对象，避免线程冲突
- 主线程统一写 parquet + 更新状态库，避免写入竞态
- 若指定 GPU 初始化失败，会跳过该卡并打印告警

---

## 7. 侧脸检出调参建议

建议优先按下面顺序调：

1. 打开翻转检测：`--enable-flip-pass`
2. 提升重试尺寸：`--det-sizes 640x640,960x960,1280x1280`
3. 降低 fallback 阈值：`--det-thresh-fallback 0.15`
4. 若误检增多，收紧几何过滤：
   - 增大 `--min-face-area-ratio`
   - 减小 `--max-bbox-aspect`

参考图如果大量是 `300x300` 正脸特写，建议启用/保留参考图兜底参数：

1. 参考图专用低阈值：`--reference-det-thresh 0.10`
2. 参考图自动 padding 重试：`--reference-pad-ratios 0.5,1.0`
3. 仅对小图触发 padding：`--reference-small-side-threshold 384`
4. 多参考图聚合优先用：`--reference-agg max`（召回优先）

---

## 8. 当前实现状态（对齐千万级需求）

已落地：

1. 多文件滚动写 parquet，输出写到固定根目录（安全符号路径文件名）。
2. 两阶段缓存：`cache-post-faces` + `match-from-cache`，支持 `full` 串联。
3. 姿态字段（基于关键点）已加入输出，可用于二次过滤。
4. 并行数据预取（`prefetch-workers`）+ 离线匹配并行（`match-workers`）。
5. SQLite(WAL) 任务状态 + `--resume` 断点续跑 + 失败重试。
6. 单机多 GPU 任务预分配与并行执行（按卡分片，线程隔离）。

仍建议后续继续增强：

1. 多进程/多机切分调度（按 post bucket 分片跑）。
2. 结果数据集级 compaction（控制小文件数量）。
3. 更严格的幂等写入协议（跨崩溃窗口的 exactly-once）。
