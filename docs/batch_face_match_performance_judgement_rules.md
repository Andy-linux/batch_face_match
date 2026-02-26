# `batch_face_match.py` 运行时效与负载判读规则

本文给出一套可落地的判读标准，用于回答以下问题：

- 运行时长是否正常
- 各阶段效率是否达标
- 哪个环节负载更重（瓶颈在哪）
- 是否“平均”（多 worker / 多 GPU 是否均衡）
- 链路整体是否均衡

> 适用版本：当前仓库内 `batch_face_match.py` 的统计字段（`run_meta.json` 结构）。

---

## 1) 数据来源（判读输入）

优先使用 `run_meta.json`，其次是终端日志。

- `run_meta.json`：默认在结果目录下，或 `--output-meta-json` 指定路径。
- 终端日志：`[ref-progress]`、`[cache-progress]`、`[match-progress]`、`cache done`、`match done`。

关键字段位置（`run_meta.json`）：

- `stats.ref_embed.*`
- `stats.cache.*`
- `stats.match.*`
- `stats.missing_ref_*` / `stats.missing_post_*`

---

## 2) 指标口径定义

### 2.1 时长与吞吐

- 阶段时长：`elapsed_seconds`
- 平均吞吐：`images_per_second` / `references_per_second`

说明：

- 这里的吞吐是“阶段平均值”，不是瞬时值。
- `run_mode=full` 时可比较 `ref_embed/cache/match` 三段；
  非 `full` 只比较实际执行到的阶段。

### 2.2 任务与质量

- 失败率：`tasks_failed / max(tasks_processed + tasks_failed, 1)`
- 完成率：`tasks_processed / max(tasks_total, 1)`
- 状态分布：`task_state_counts`、`image_status_counts`、`decision_counts`

### 2.3 负载均衡（按 worker/GPU）

可用字段：

- `ref_embed.gpu_worker_assignments`
- `ref_embed.gpu_worker_processed_refs`
- `ref_embed.gpu_worker_processed_images`
- `cache.gpu_worker_assignments`
- `cache.gpu_worker_processed_images`

推荐计算量：

- `avg`：平均处理量
- `max/avg`：峰值与平均比
- `cv`：变异系数（标准差/平均）

> `match` 阶段当前没有按 worker 拆分统计，无法做同精度均衡判断。

### 2.4 数据覆盖影响

- 缺参考图丢弃比例：
  `missing_ref_pairs_dropped / (pairs_total + missing_ref_pairs_dropped)`
- 缺 post 图丢弃比例：
  `missing_post_pairs_dropped / (pairs_total + missing_post_pairs_dropped)`

---

## 3) 判读阈值（红黄绿）

### 3.1 阶段时长占比（瓶颈定位）

定义：

- `stage_share = stage_elapsed / sum(all_stage_elapsed)`

判定：

- 绿：最大 `stage_share <= 45%`（链路较均衡）
- 黄：`45% < 最大 stage_share <= 60%`（有明显主瓶颈）
- 红：`最大 stage_share > 60%`（单阶段强瓶颈）

### 3.2 平均吞吐（效率）

判定建议（以本机历史基线为主）：

- 绿：`>= 基线 90%`
- 黄：`70% ~ 90%`
- 红：`< 70%`

无历史基线时，可先连续跑 3 次取中位数作为基线。

### 3.3 失败率（稳定性）

- 绿：`< 0.5%`
- 黄：`0.5% ~ 2%`
- 红：`> 2%`

补充：`worker_init_failures > 0` 至少判黄；若所有 GPU 初始化失败并回退 CPU，通常判红。

### 3.4 负载均衡（ref/cache 阶段）

先看分配，再看实际处理量。

判定规则（`max/avg` 与 `cv` 同时参考）：

- 绿：`max/avg <= 1.25` 且 `cv <= 0.20`
- 黄：`max/avg <= 1.60` 且 `cv <= 0.35`
- 红：其他情况

说明：

- `gpu_task_split=post-hash` 在数据天然偏斜时可能不均衡，这是预期现象。
- 若红色长期出现，可试 `round-robin` 做 A/B 对比。

### 3.5 数据覆盖（输入完整性）

缺参考图丢弃比例：

- 绿：`< 5%`
- 黄：`5% ~ 20%`
- 红：`> 20%`

缺 post 图丢弃比例：

- 绿：`< 1%`
- 黄：`1% ~ 5%`
- 红：`> 5%`

> 覆盖问题优先级通常高于算力调优。

---

## 4) 一次跑批的标准判读流程

1. **先看覆盖**：`missing_ref_*` / `missing_post_*` 是否过高。  
2. **看瓶颈阶段**：比较 `ref_embed/cache/match` 的 `elapsed_seconds` 占比。  
3. **看效率**：对照基线看 `images_per_second` / `references_per_second`。  
4. **看均衡**：检查 ref/cache 的 worker 分配与实际处理量（`max/avg`、`cv`）。  
5. **看稳定性**：失败率、`worker_init_failures`、`task_state_counts` 是否异常。

---

## 5) 结论模板（建议直接复用）

可在日报/复盘中用以下模板：

- 总体：`健康/可接受/异常`
- 主瓶颈：`ref_embed/cache/match`
- 覆盖风险：`missing_ref=xx%`，`missing_post=xx%`
- 效率：`cache=xx img/s`，`match=xx img/s`（相对基线 `xx%`）
- 均衡：`ref 阶段 绿/黄/红`，`cache 阶段 绿/黄/红`
- 处置建议：`数据补齐` / `参数调优` / `资源扩容`

---

## 6) 异常到动作的映射

- `missing_ref` 高：优先补齐 ref 目录/manifest，或用预处理生成更干净 `pairs_runtime.csv`。
- `missing_post` 高：检查 post manifest 构建与 URL 可达性。
- `ref_embed` 慢：先看 `reference_scope` 是否过大，再看 `gpu_device_ids`、`reference_cache` 命中率。
- `cache` 慢：优先排查 IO/网络；调 `prefetch_workers`、`prefetch_inflight`、`cache_http_*`。
- `match` 慢：调 `match_workers`，并检查 `emit_all_faces` 是否导致行数膨胀。
- 负载不均衡：对比 `post-hash` vs `round-robin`，观察 `max/avg` 与 `cv` 变化。

---

## 7) 当前能力边界（重要）

当前脚本可判读“阶段统计与分配均衡”，但**不等同于系统监控**：

- 无 GPU 利用率/显存实时监控
- 无 CPU、内存、磁盘、网络带宽指标
- `match` 阶段暂无 worker 级细粒度负载分布

因此建议：

- 跑批判读用本文规则
- 资源根因分析同时配合 `nvidia-smi`、`pidstat`、`iostat`、`sar`
