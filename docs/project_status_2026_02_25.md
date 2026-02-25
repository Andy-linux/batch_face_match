# 项目状态记录（2026-02-25）

## 1. 目标与背景

本文档用于给后续维护/排障提供统一上下文，重点覆盖 `batch_face_match.py` 当前的 URL 缓存模式、输入约束、阶段关系和排障抓手。

- 目标：在不改代码行为的前提下，确保多人协作时能快速定位问题并安全扩展。
- 当前主链路：基于 InsightFace 的批量人脸匹配，两阶段核心仍是「先缓存 post 人脸特征，再离线匹配」。
- 当前关键变化：cache 阶段新增 URL 模式并完善 HTTP 拉取鲁棒性，但参考图（ref）阶段仍是本地路径读取。

## 2. 当前架构（Upstream / Midstream / Downstream）

### 2.1 Upstream（输入构建）

- 必要输入关系仍不变：`pairs.csv` + post 输入（`post_images.csv`/manifest/目录）+ references 输入（CSV/manifest/目录/单图）必须同时具备。
- `pairs.csv` 决定 `(reference_id/person_id, post_id)` 的匹配范围，是任务边界的唯一来源。
- `extract_pairs_from_parquet.py` 可从 links parquet 生成 `pairs.csv`，并可选生成 ref/post manifest，仍是推荐入口。
- manifest/pairs 组合仍是控制 IO 范围和断点续跑稳定敏感关键（尤其大规模数据）。

### 2.2 Midstream（batch_face_match 主流程）

- `run-mode=cache-post-faces`：读取 post 图像并检测/提 embedding，输出 cache parquet。
- `run-mode=match-from-cache`：仅消费 cache parquet 做离线匹配，便于阈值调参和复跑。
- `run-mode=full`：串联 ref_embed + cache + match。
- 断点续跑基于 SQLite 状态库，按 stage + task_key 追踪任务状态。

### 2.3 Downstream（输出与观测）

- cache 输出：`cache-root/post_bucket/*/*.parquet`（按 post bucket 分区滚写）。
- match 输出：`output-root/*.parquet` + `_manifest.json`。
- 元数据输出：`run_meta.json`（或 `--output-meta-json`），含配置快照、stage keys、统计信息，作为回溯依据。

## 3. 已实现关键变更（截至 2026-02-25）

1. cache 阶段支持 URL 模板模式：
   - `--cache-image-base-url`
   - `--cache-image-extension`
2. URL 模式 HTTP 加载使用 `requests`，并带 timeout/retry/backoff 参数：
   - `--cache-http-timeout`
   - `--cache-http-retries`
   - `--cache-http-backoff`
3. 预取与推理解耦：新增 `iter_prefetched_images`，先异步取图，再交给检测推理。
4. 每个 GPU worker 内支持可配置预取并发：
   - `--prefetch-workers`（每 worker 预取线程数）
   - `--prefetch-inflight`（每 worker 在途窗口）
5. stage-key 已纳入 URL 模式关键参数：
   - `cache_image_base_url`
   - `cache_image_extension`
6. cache 阶段统计增强：
   - `gpu_worker_processed_images`
   - `image_source_mode`
7. post 图片 `image_id` 缺失时，默认从 `image_path`（URL 时取路径文件名）推导，降低 URL 输入门槛。
8. 新增重复 task key 保护：同一 `post_id::image_id` 若对应不同 `image_path`，直接报错，避免缓存任务歧义。

## 4. 现状边界与已知风险

### 4.1 现状边界（必须明确）

- references 阶段仍按本地路径读取（`cv2.imread(resolve_path(...))`），不属于 URL 模式覆盖范围。
- URL 模式只影响 cache 阶段 post 图来源；ref 侧仍需本地可读文件。

### 4.2 已知风险

- `image_id` 在同一 post 内不唯一会引发任务冲突。
- `post_images` 中同一 `post_id::image_id` 映射到不同 `image_path` 会触发 `ValueError`。
- URL 模式下若 URL 文件名与 `image_id` 推导不一致，可能造成命中错误对象。
- 网络抖动会导致 `IMAGE_READ_ERROR` 上升；需结合 retry/backoff 与服务端限流策略调优。
- `--resume` 与 stage-key/input_key 不匹配时会被阻断（或告警覆盖），需按策略更换 state db。

## 5. 故障排查清单（Checklist）

- 检查输入三件套是否齐全：references、`pairs.csv`、post 输入。
- 确认 `pairs.csv` 的 id 列是 `person_id` 或 `reference_id`，且与 references id 语义一致。
- 检查 post 输入中 `image_id` 是否在每个 post 内唯一。
- 若使用 URL 模式，确认模板能拼出真实可访问地址：`{base_url}/{post_id}/{image_name}.{ext}`。
- 检查 `run_meta.json` 中 `config.cache_image_base_url/cache_image_extension` 与预期一致。
- 检查 state db 是否复用不当（input_key/stage_key 不一致）。

## 6. Debug Playbook（优先看哪些指标/日志）

### 6.1 先看启动摘要

- `Cache image URL template: ...` 或 `Cache image source: task image_path ...`
- `Cache prefetch (per worker): workers=... inflight=...`
- `Cache HTTP settings: timeout=... retries=... backoff=...`（URL 模式）
- `Cache stage device split (...)`（确认 GPU/CPU 分片是否符合预期）

### 6.2 运行中关键日志

- `[cache-progress] ... rows=... faces=... speed=... [done=... failed=...]`
- worker 启停日志（`starting to process` / `completed all` / `exited early`）
- 任务键冲突报错：`Duplicate post_id::image_id keys found with different image_path values`

### 6.3 运行后看元数据统计

- `stats.image_source_mode`：`url-template` 或 `path`
- `stats.gpu_worker_processed_images`：看 worker 负载是否极度不均
- `stats.image_status_counts`：定位 `OK/NO_FACE/IMAGE_READ_ERROR/...` 比例
- `stats.tasks_failed` 与 `task_state_counts`：判断失败是否集中于某阶段
- `config.cache_*` 与 `stage_keys.cache`：确认本次配置是否触发新 stage key

## 7. 下一步建议

1. 对 URL 模式输入加预检查脚本：提前校验 `post_id::image_id` 唯一性与 URL 可访问率。
2. 在文档流程中固定“先生成 pairs/manifest，再跑 batch”范式，减少临时 CSV 手工错误。
3. 为常见 `IMAGE_READ_ERROR` 场景补充样例排障 SOP（DNS、鉴权、限流、404 比例阈值）。
4. 评估给 references 增加可选 URL 读取能力（如后续业务需要远程 ref）。
