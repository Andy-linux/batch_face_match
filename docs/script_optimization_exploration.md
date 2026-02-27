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
   - 针对 `ref_embed`、`cache`、`match`、`annotate` 分别计算。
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

---

## 8. 吞吐链路专项复盘（新增）

本节聚焦当前主问题：`cache-post-faces` 阶段的吞吐稳定性与扩展性。

### 8.1 目标（Why）

1. 面向大批量任务（例如 5M post images / 周）稳定跑完。
2. 保证 `detect + embedding` GPU 链路持续吃满，减少“等图”空转。
3. 去掉对 R2 FUSE 挂载的强依赖，改为直接 URL 拉取，提升可部署性与可控性。

### 8.2 现状链路与问题（As-Is）

当前 worker 的热路径是串行的：

`cv2.imread(...) -> detect_faces_with_strategy(...) -> embedding 写行 -> 下一张`

即使有多 GPU worker 线程，单 worker 内仍会出现：

1. 读图与推理绑定在同一串行链路。
2. 当单次读图抖动（网络/FUSE 延迟 spike）时，该 worker 的 GPU 推理会被直接阻塞。
3. 延迟抖动会放大整体吞吐抖动，导致每卡利用率不稳定。

### 8.3 目标链路（To-Be）

将图片来源切换为 URL，采用“预下载 + 背压 + 推理解耦”模型：

1. URL 规范：`https://data.example-media.test/{post_id}/{image_name}.webp`
2. Producer（I/O）：按 task 预拉取 URL bytes，`cv2.imdecode` 到内存图像。
3. Consumer（GPU）：只做 `detect + embedding`，不再阻塞等待网络。
4. 背压：每 GPU worker 使用有界 inflight 队列，避免无限预取导致内存膨胀。

### 8.4 关键改善点（What/Where）

围绕 `cv2.imread + 检测 + embedding` 的改造点：

1. **读图与推理解耦**：将读取（含 URL 下载与解码）从 `process_cache_task_with_app` 主推理链路剥离。
2. **按 GPU worker 独立预取**：每卡独立 I/O 池与 inflight 队列，避免跨卡抢占与抖动扩散。
3. **预下载背压**：队列满时阻塞 Producer，限制峰值内存与连接并发。
4. **可回退**：保留本地路径读取作为 fallback，不阻断既有流程。

### 8.5 风险、副作用与控制

1. **内存压力**：inflight 张图驻留内存（约 `image_bytes_decoded * inflight * gpu_workers`）。
   - 控制：默认小窗口（如每 worker `8~16`），并提供 CLI 可调。
2. **CPU 解码压力**：`imdecode` 并发增大时 CPU 占用上升。
   - 控制：限制每 worker prefetch threads（建议 `4~6` 起步）。
3. **网络抖动/限流**：URL 拉取可能出现 timeout/429/5xx。
   - 控制：短重试（指数退避）、超时上限、错误码落盘（`IMAGE_READ_ERROR`）。
4. **顺序与一致性**：异步后必须保证 task 与结果一一对应。
   - 控制：队列元素携带原 task，消费后按 task_key 产出结果。

### 8.6 参数建议（第一版）

按“每 GPU worker”维度配置，不建议直接沿用全局大并发：

1. `cache_prefetch_workers = 4~6`
2. `cache_prefetch_inflight = 8~16`
3. `http_timeout = 10~30s`
4. `http_retries = 2~3`（仅网络类失败）

说明：你的前提是“网络不是瓶颈”，因此优先追求稳定而非盲目拉高并发。

### 8.7 实施手段（How）

1. 新增 URL 加载器：`requests.Session + HTTPAdapter(pool)` 下载 bytes，`cv2.imdecode` 返回 BGR。
2. 将预取迭代器通用化（任务 -> 图像），在 cache worker 中接入已有 `iter_prefetched_images`。
3. `process_cache_task_with_app` 改为“只做推理与组装行”，读图逻辑外提。
4. 在 meta 中新增可观测项：下载耗时分位、解码耗时、GPU 推理耗时、队列深度、每卡吞吐。

### 8.8 验收标准（Done）

1. 小样本压测下，吞吐较当前基线提升或至少抖动明显下降。
2. GPU 利用率更平稳，长尾等待时间下降。
3. 无显著 OOM、无持续网络错误风暴，错误有可追踪状态码。
4. URL 模式与本地路径模式均可运行（可灰度切换）。

### 8.9 当前实现状态（2026-02-25）

已完成（代码已落地）：

1. cache 阶段接入 URL 读图能力：支持 `--cache-image-base-url` + `post_id/image_name.ext` 模板拼接。
2. `iter_prefetched_images` 改为通用预取器：读取函数可插拔，支持本地路径与 HTTP URL。
3. 读图与推理解耦：`process_cache_task_with_app` 改为只处理检测/embedding 与结果组装。
4. 每 GPU worker 独立预取与背压：`prefetch_workers/prefetch_inflight` 作为“每 worker”维度配置。
5. URL 读取容错：HTTP 超时、重试、退避参数化（`cache_http_timeout/retries/backoff`）。
6. 断点续跑一致性：cache stage key 纳入 URL 源配置，切换来源时自动触发该 stage 重置。
7. 可观测性增强：cache 统计新增 `gpu_worker_processed_images` 与 image source mode 字段。

---

## 9. 本轮在线观测记录（2026-02-26）

本节记录一次真实运行中的吞吐与资源利用快照，并沉淀后续优化路线。

### 9.1 运行阶段确认

观测结论：

1. 先完成了 `cache-post-faces` 阶段，再进入 `match-from-cache`。
2. cache 阶段完成时日志：
   - `images=17666`
   - `speed=11.19 img/s`
3. 进入 match 阶段后，开始按 bucket 读取 cache 并比对。

### 9.2 在线吞吐快照（match 阶段）

基于 `runtime_state.sqlite3` 连续采样 60 秒得到：

1. `match done` 从 `2080` 增长到 `2232`。
2. 增量 `152` tasks / `60.12s`，约 `2.53 img/s`。
3. 同期进程 CPU 约 `181%~183%`（约 2 核）。
4. 同期 GPU 利用率约 `0%`（此阶段本来就主要是 CPU 比对，不走 GPU 推理）。

### 9.3 本轮问题判定

1. cache 阶段吞吐尚可（约 11 img/s），但多卡利用仍偏低。
2. match 阶段吞吐明显下降（约 2.5 img/s），且 CPU 利用不高（仅约 2 核）。
3. 当前资源形态呈现“CPU 未吃满 + GPU 空闲”，与大任务目标不匹配。

### 9.4 已记录优化路线（缓存阶段）

1. **预取消费改为 `as_completed`**：避免 FIFO 头阻塞（Head-of-Line blocking）。
2. **每 GPU 支持多 worker**（例如 2~4/卡）：提高并行深度，减轻“单卡单 worker”瓶颈。
3. **参数联动调优**：引入 `cache_workers_per_gpu` 后，下调每 worker 的
   `prefetch_workers/prefetch_inflight`，避免总并发过量。

### 9.5 已记录优化路线（匹配阶段）

> 本轮新增：match 阶段 CPU 吞吐不足专项。

1. **并行粒度从“每图按 refs 并行”扩展到“图片任务级并行”**：
   当前线程池主要在单图内按 `refs` 并发；当每图 refs 不多时，线程池吃不满。
2. **bucket 级流水线化**：
   将“读 bucket cache”和“当前 bucket 比对”解耦，允许预读下一 bucket。
3. **小 bucket 合并调度**：
   降低大量小 bucket 带来的循环/调度开销。
4. **向量化比对路径**：
   对同一 image 的多 reference 相似度计算尽量批量化，减少 Python 循环开销。
5. **进度口径修正**：
   当前 `match-progress` 的分母为动态 `tasks_total`，会出现“bucket 很早但进度 100%”的视觉误导；
   改为基于静态总任务量或双指标展示（已发现/已完成）。

### 9.6 下一步执行顺序（建议）

1. P0：cache 预取 `as_completed` + `cache_workers_per_gpu`（先拿到可见吞吐增益）。
2. P1：match 阶段任务级并行（核心解决低 CPU 利用）。
3. P1：match 进度口径修正（提升可观测性与判断准确度）。

### 9.7 match 阶段优化细化（新增）

> 触发背景：在线观测到 match 吞吐约 `2.53 img/s`，进程 CPU 约 `181%~183%`（约 2 核），
> GPU 基本空闲；与大任务期望不匹配。

#### 9.7.1 当前瓶颈拆解

1. **并行粒度不对称**：
   `run_match_stage` 外层按 `bucket -> post -> image` 串行推进，`match_workers`
   仅在“单图内 refs”上并发；当每图 refs 较少时线程池难吃满。
2. **标注图额外 I/O 开销高**：
   `emit_annotated_images=True` 时，match 阶段会再次读取原图（URL 场景会二次下载）并写盘。
3. **bucket 读取 Python 化成本高**：
   `read_cache_bucket_rows` 目前走 `to_pylist()`，对象化开销与 GC 压力较大。
4. **进度口径误导**：
   当前 `match-progress` 使用动态 `tasks_total`，会出现“bucket 早期但进度 100%”现象。

#### 9.7.2 优化路线（按优先级）

##### P0（先做，低风险高收益）

1. **生产跑默认关闭标注图**：
   大任务默认 `emit_annotated_images=False`，仅在抽样/排障场景开启。
2. **refs 并发阈值化**：
   当单图 refs 数较少（如 `<=4`）时走同步分支，避免 futures 调度开销。
3. **进度口径修正**：
   改为静态总任务量，或同时输出“静态总量进度 + 已发现任务进度”。

##### P1（结构性优化）

1. **任务级并行主导**：
   从“单图内 refs 并行”升级为“图片任务级并行”主路径。
2. **bucket 预读流水线**：
   当前 bucket 计算时并发预读下一 bucket，隐藏一部分 parquet 读取耗时。
3. **小 bucket 合并调度**：
   避免大量小 bucket 带来的循环与调度固定成本。

##### P2（深度优化）

1. **减少 `to_pylist()` 热路径开销**：
   尽量在列批级别处理，降低 Python dict/list 构造量。
2. **向量化比对增强**：
   复用批量矩阵计算路径，减少 Python 层循环次数。

#### 9.7.3 验收目标（match 专项）

1. 在相同输入和硬件下，match 吞吐显著提升（目标先提升 1.5x 以上）。
2. CPU 利用率从“约 2 核”提升到更接近可用核心规模。
3. 进度日志与实际 bucket 进展一致，消除误导性“早期 100%”。
4. 结果一致性不变（行数、decision 分布、失败语义保持可比）。

---

## 10. 最新状态更新（2026-02-26）

> 本节为“当前代码已落地状态 + 近期执行计划”快照，优先以 `batch_face_match.py` 现状为准。

### 10.1 已落地能力（代码已实现）

1. **`state_db` 跨模式复用已完成**
   - 已由 `run_key` 迁移为 `input_key`，并引入分阶段 `stage_key`（`ref_embed/cache/match/annotate`）。
   - `stage_key` 变更时只重置对应 stage；支持 `--strict-stage-key` 严格模式。
   - 兼容旧库：检测到 legacy task rows（无 stage_key）会按 stage 自动清理并提示。

2. **参考图范围裁剪已完成（P0）**
   - 已支持 `reference_scope=active-posts|all-pairs`。
   - `active-posts` 下仅处理当前有有效 post 图任务关联到的 reference 子集。
   - 已落地 missing 策略：`missing_ref_policy`、`missing_post_policy`。

3. **参考 embedding 持久化缓存已完成（P0）**
   - 已支持 `reference_cache` + `reference_cache_root`。
   - 命中/未命中/写入统计已输出到终端和 meta。

4. **参考阶段多 GPU 并行已完成（P1）**
   - 参考图阶段已支持按 `gpu_device_ids` + `gpu_task_split` 分片并行。
   - 启动时打印 `providers / requested / usable / device split`。
   - 已输出每 worker refs/images 处理统计。

5. **cache 阶段吞吐优化已落地（Now + Next）**
   - 新增 `prefetch_consume_mode=fifo|as-completed`，默认 `as-completed`（减轻 HOL 阻塞）。
   - 新增 `cache_workers_per_gpu` + `cache_prefetch_autoscale`。
   - autoscale 已加安全约束：有效 worker 数受 prefetch 预算上限限制，避免并发失控。
   - 输出 effective 参数与 worker 分配统计到日志/meta。

6. **match 阶段并行优化已落地（Now + Next）**
   - 新增 `match_parallel_mode=refs|tasks`（当前默认 `tasks`）。
   - 新增 bucket 流水线与调度参数：
     - `match_bucket_prefetch`
     - `match_bucket_merge_min_images`
   - 进度口径已修正：同时维护 `tasks_total_static` 与 `tasks_discovered`。

7. **标注图两阶段流水线已落地（Now）**
   - match 阶段不再同步写标注图；标注改为独立 `annotate` 阶段（位于 match 之后）。
   - `emit_annotated_images=False` 时仅运行 cache+match 主链路，避免标注 I/O 干扰主吞吐。
   - `annotated_sample_rate` 仍按 task_key 稳定采样，且采样/路径配置只影响 annotate 的 `stage_key`。

8. **cache 检测汇总输出已落地（Now）**
   - 新增 `emit_cache_detection_summary` + `cache_detection_summary_root`。
   - cache 阶段结束后可自动生成扁平 parquet 汇总（含 `row_type=image/face` 的检测字段，去掉 embedding）。
   - 用于替代按 bucket 分片直读，便于统计和下游利用。

9. **参数解析与校验增强已落地**
   - `normalize_args` 统一清洗空字符串/`None` 文本，标准化 URL/扩展名/GPU 列表。
   - 新增参数范围校验：采样率、worker 数、bucket merge 阈值等。
   - 运行 meta 已包含关键新参数与 cache effective 参数快照。

### 10.2 当前默认值（代码快照）

> 以下为当前 `CONFIG` 默认，不等同于“生产推荐值”。

1. `emit_annotated_images=True`
2. `annotated_sample_rate=1.0`
3. `prefetch_workers=32`
4. `prefetch_inflight=64`
5. `cache_workers_per_gpu=4`
6. `cache_prefetch_autoscale=True`
7. `prefetch_consume_mode=as-completed`
8. `match_workers=48`
9. `match_ref_async_threshold=4`
10. `match_parallel_mode=tasks`
11. `match_bucket_prefetch=True`
12. `match_bucket_merge_min_images=0`
13. `emit_cache_detection_summary=True`
14. `cache_detection_summary_root=output/cache_detection_summary`

### 10.3 现阶段风险与注意点

1. 当前默认值偏“激进吞吐”导向，生产首跑建议按数据规模与硬件先降并发灰度。
2. `emit_annotated_images=True` + `sample_rate=1.0` 在大任务下会放大 I/O 和写盘成本。
3. `match_parallel_mode=tasks` 通常吞吐更高，但内存与对象分配压力也更高。
4. `cache_prefetch_autoscale` 建议保持开启；关闭后总并发会按 worker 数放大。
5. URL 模式仍受上游网络尾延迟影响，需结合超时/重试参数和样本压测调优。

---

## 11. 下一步计划（2026-02-27 起）

### 11.1 P0：参数基线与灰度策略固化（优先）

1. 形成三档推荐参数模板（小流量 / 常规 / 大吞吐），覆盖 CPU/GPU/内存约束。
2. 对 `refs` vs `tasks`、`fifo` vs `as-completed` 做 A/B 压测并沉淀推荐条件。
3. 补充“生产保守默认”建议（尤其标注图开关和采样率）。

### 11.2 P1：match 热路径继续降本

1. 优化 `read_cache_bucket_rows` 的 Python 对象化成本（减少 `to_pylist()` 热路径）。
2. 扩展向量化比对路径，降低 `tasks` 模式下 Python 循环开销。
3. 评估自适应 bucket 合并策略（按历史吞吐和任务密度动态调度）。

### 11.3 P1：可观测性与稳定性增强

1. 在 meta 增加更细粒度耗时分解（读 cache / 比对 / 写盘 / 标注图）。
2. 增加参数组合告警（例如过高 inflight 导致潜在内存风险）。
3. 增加每卡/每 worker 吞吐与失败类型分布，便于快速定位瓶颈。

### 11.4 P2：测试与文档收敛

1. 增补轻量 pytest（参数归一化、参数校验、stage resume 行为）。
2. 更新 `docs/batch_face_match_config.md`，补全新参数解释与示例。
3. 补充一套“单机多卡 + URL 模式”的标准回归命令清单。

### 11.5 验收口径（下一轮）

1. 相同输入下，match 吞吐较基线继续提升，且 CPU 利用更接近可用核心规模。
2. cache 阶段吞吐更平稳（尾延迟波动下降），无明显 OOM/错误风暴。
3. 日志和 meta 可直接回答“慢在哪、卡在哪、该调哪个参数”。
