# `batch_face_match.py` 调整探索文档（阶段计划）

本文记录当前脚本的关键问题、改造方向和落地顺序，重点覆盖：

1. `run_mode` 切换时的 `state_db` 复用问题。
2. `match-from-cache` 仍然慢的根因与优化策略。
3. 单机多卡未按预期生效/失败的原因与排查。

---

## 1. 现状与核心问题

### 1.1 状态恢复问题（模式切换报错）

当前逻辑会在 `run_key` 中包含 `run_mode`，导致：

- 用同一个 `state_db` 先跑 `cache-post-faces`，再切 `match-from-cache` 时触发 `run_key mismatch`。
- 结果是用户必须频繁换 `state_db` 或 `--no-resume`，体验差。

### 1.2 性能问题（`match-from-cache` 仍然耗时）

核心现象：

- 即便 post 缓存已完成，进入 `match-from-cache` 仍需较长时间。
- 日志持续输出 `Processing reference x/xxxxx`，表现为“像卡住”。

根因分解：

1. `match-from-cache` 前仍会做参考图 embedding 预处理。
2. 参考图按 `references_root` 全量扫描与加载，目录数大时非常慢。
3. 参考图 embedding 目前主要是单卡路径（cache 阶段才有成熟多卡并行）。
4. 数据交集较小但 pairs 很大时，会出现“前置成本高、有效产出低”。

### 1.3 多卡问题

常见现象：

- 配了 `gpu_device_ids=0,1,2,3`，但实际只用到部分卡，或探测失败回落 CPU。

常见原因：

- 进程环境实际可见 GPU 数量不足（`CUDA_VISIBLE_DEVICES`、容器配额、调度限制）。
- ORT 初始化某些卡失败，当前策略会跳过失败卡。
- 参考图阶段未并行到多卡，导致“看起来多卡没生效”。

---

## 2. 第一部分改造计划：`state_db` 可跨模式复用

### 2.1 目标

- 同一输入配置下，允许 `full / cache-post-faces / match-from-cache` 切换复用同一个 `state_db`。
- 只重置“受影响的 stage”，而不是全局拒绝恢复。

### 2.2 设计

1. 将 `run_key` 改为 `input_key`：
   - 去掉 `run_mode`，仅包含输入来源、模型关键参数、输出分桶等。
2. 引入 `stage_key`：
   - 针对 `ref_embed`、`cache`、`match` 分别计算。
3. 恢复策略：
   - `input_key` 一致：允许复用运行上下文。
   - 某 stage 的 `stage_key` 变更：仅重置该 stage 任务状态。
4. 安全策略：
   - 提供严格模式开关：`stage_key` 不一致时可选择报错而非自动重置。

### 2.3 实施步骤

1. 代码层新增 `input_key`/`stage_key` 存储结构（SQLite `run_meta`）。
2. 调整恢复入口逻辑（替换当前全局 `run_key mismatch`）。
3. 更新 `docs/batch_face_match_config.md` 中 `resume` 说明。
4. 补充回归测试：
   - `cache-post-faces -> match-from-cache` 同库切换成功。
   - 改动仅影响单 stage 时，不重置其它 stage。

### 2.4 验收标准

- 同一 `state_db` 下切模式不再报错。
- 已完成 stage 可复用，未变更 stage 不被误清空。

---

## 3. 第二部分改造计划：参考图预处理性能优化

### 3.1 先回答“是否每个参考图都会遍历全量输入图”

不是。当前流程不是“每个参考图遍历所有 post 图”的笛卡尔积。

- post 图检测在 cache 阶段一次完成。
- match 阶段从 cache 读取 post 人脸向量，再按 pair 关系计算相似度。

真正慢点在于：进入匹配前，参考图 embedding 仍在全量重建。

### 3.2 优化策略（按优先级）

#### P0：只处理“实际需要的 reference_id”

- 从 pairs 先提取本次涉及的 reference 集合。
- `load_references`/`load_reference_embeddings` 只处理该子集。

预期收益：当 references_root 很大但本次只命中部分人时，耗时显著下降。

#### P0：参考 embedding 持久化缓存

- 新增 `reference_cache_root`（parquet 或 npy+索引）。
- 缓存键：`reference_id + image_path + size + mtime + model_profile_hash`。
- 命中则直接载入 embedding，未命中再推理。

预期收益：重复跑批时参考图阶段可从“分钟/小时”降到“秒/分钟级”。

#### P1：参考图阶段多 GPU 并行

- 复用 cache 阶段 worker 框架：按 hash 将 reference task 分片到 `gpu_device_ids`。
- 每卡独立模型实例，主线程汇总写入缓存与状态。

预期收益：参考预处理接近线性加速（受 I/O 与模型初始化影响）。

#### P1：跳过无效输出膨胀

- 增加开关：是否输出 `POST_NO_IMAGES` 的逐 pair 明细行。
- 默认可仅统计计数，减少无意义写盘与下游扫描成本。

#### P2：目录扫描索引化

- 对 `references_root`/`posts_root` 建轻量索引（可增量刷新）。
- 降低每次启动时的文件系统遍历时间。

### 3.3 预估复杂度变化

- 现状：`O(all_references_embed + matched_posts_read + pair_match)`
- 目标：`O(needed_references_embed_or_cache_hit + matched_posts_read + pair_match)`

其中 `needed_references_embed_or_cache_hit` 应远小于全量参考图。

---

## 4. 第三部分：多卡失败原因与排查方案

### 4.1 根因分类

1. 环境可见卡数量不足：
   - `CUDA_VISIBLE_DEVICES`、容器参数、调度器资源限制导致只能看到部分卡。
2. 单卡初始化失败：
   - 驱动/CUDA/cuDNN/权限问题，某些设备初始化报错后被跳过。
3. 逻辑层未覆盖：
   - 当前参考图阶段未并行到多卡，导致总体吞吐仍偏单卡表现。

### 4.2 快速排查清单

1. `nvidia-smi -L`（当前进程环境可见卡数量）
2. `echo $CUDA_VISIBLE_DEVICES`
3. `python -c "import onnxruntime as ort; print(ort.get_available_providers())"`
4. 运行 `test_insightface.py --gpu-device-ids 0,1,2,3 --require-cuda`
5. 检查脚本日志中的：
   - `skip gpu:x (init failed)`
   - `Cache stage device split (...)`

### 4.3 文档与日志增强建议

- 启动时打印“可见 GPU 数、请求 GPU 列表、实际可用 GPU 列表”。
- 统计每卡处理任务数与吞吐，输出到 meta json。

---

## 5. 落地里程碑

### M1（优先）

1. `input_key/stage_key` 改造（跨模式复用 state_db）。
2. 仅处理本次涉及 reference 子集。

### M2

1. 参考 embedding 持久化缓存。
2. 跳过 `POST_NO_IMAGES` 明细行（可配置）。

### M3

1. 参考阶段多 GPU 并行（已完成 P0）。
2. 目录扫描索引化与更多可观测指标（索引化已由 manifest 方案落地一版）。

M3-P0 当前落地项：

- 参考 embedding 阶段复用多 worker 架构，按 `gpu_task_split` 分片到多卡。
- 启动时打印 ref 阶段 `providers / requested GPUs / usable GPUs / device split`。
- 输出 ref 阶段统计到 meta：
  - `references_per_second`
  - `images_per_second`
  - `gpu_worker_assignments`
  - `gpu_worker_processed_refs`
  - `gpu_worker_processed_images`
  - `status_counts`

---

## 6. 回滚与风险控制

- 每个里程碑都保留开关，支持回退到旧路径。
- 先在小样本（例如 1k refs + 1k posts）压测，再放大。
- 输出 schema 变更保持向后兼容（新增字段不删旧字段）。

---

## 7. 当前临时运行建议（过渡期）

1. 不要直接用全量 `pairs_all.csv` 做大跑；优先过滤有效交集。
2. 首次排查可先 `det_mode=fast`，跑通后再切 `recall`。
3. `match-from-cache` 必须确认 `cache_input_root` 指向真实存在目录。
4. 模式切换期间，若尚未完成 M1，可暂时分开 `state_db` 使用。
