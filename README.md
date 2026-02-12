# InsightFace 批量人脸匹配（单机多卡版）

本项目基于 InsightFace，面向大规模数据做人脸匹配，支持：

- 一人多参考图（`reference_id/person_id` 对应 1~N 张参考图）
- 一个 post 内多图检测、多人并行匹配
- 两阶段流水线（先缓存 post 人脸 embedding，再离线匹配）
- 单机多 GPU 任务预分配（启动时按分片策略分配）
- 断点续跑与幂等（SQLite WAL 状态库）
- Parquet 多文件滚动写出（按日期目录组织）

---

## 1. Ubuntu 24.04 LTS 从头部署

### 1.0 先确认运行模式（GPU 或 CPU）

- 如果你使用 `requirements.txt`（默认）：会安装 `onnxruntime-gpu`，需要系统里已经有 NVIDIA 驱动 + CUDA + cuDNN。
- 如果你只想 CPU 跑：使用 `requirements-cpu.txt`。
- 千万级任务强烈建议 GPU 模式。

### 1.1 系统依赖

```bash
sudo apt update
sudo apt install -y git curl wget build-essential pkg-config \
  libgl1 libglib2.0-0 libsm6 libxext6 libxrender1
```

### 1.2 Python 3.10（推荐）

> 项目当前按 Python 3.10 进行验证。

```bash
sudo apt install -y software-properties-common
sudo add-apt-repository ppa:deadsnakes/ppa -y
sudo apt update
sudo apt install -y python3.10 python3.10-venv python3.10-dev
```

### 1.3 创建虚拟环境并安装依赖

```bash
git clone <your-repo-url> insightface
cd insightface

python3.10 -m venv .venv
source .venv/bin/activate

python -m pip install --upgrade pip

# GPU 版本（需要 CUDA/cuDNN）
python -m pip install -r requirements.txt

# 或 CPU 版本
# python -m pip install -r requirements-cpu.txt
```

### 1.4 NVIDIA / CUDA / cuDNN（GPU 模式必需）

如果你用的是 `onnxruntime-gpu`，除了 pip 包，还必须满足：

- NVIDIA 驱动可用（`nvidia-smi` 正常）
- CUDA Runtime 可用
- cuDNN Runtime 可用

> 按当前项目锁定的 `onnxruntime-gpu==1.23.2`，建议使用 CUDA 12.x + cuDNN 9.x 组合。

很多云主机镜像可能已预装驱动/CUDA；如果已满足可跳过对应步骤。

#### 1.4.1 安装 NVIDIA 驱动（Ubuntu 24.04）

```bash
sudo apt update
sudo ubuntu-drivers devices
sudo ubuntu-drivers autoinstall
sudo reboot
```

重启后检查：

```bash
nvidia-smi
```

#### 1.4.2 安装 CUDA 12.x（官方 APT 源）

```bash
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update

# 推荐固定一个 12.x 版本（示例：12.6）
sudo apt install -y cuda-toolkit-12-6
```

#### 1.4.3 安装 cuDNN 9（CUDA 12 对应）

```bash
sudo apt install -y cudnn9-cuda-12
```

#### 1.4.4 配置环境变量并验证

```bash
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc

nvcc --version
ldconfig -p | grep cudnn
```

如果 `ldconfig` 能看到 `libcudnn`，一般表示 cuDNN 运行库已就绪。

### 1.5 GPU Provider 检查

```bash
nvidia-smi
python - <<'PY'
import onnxruntime as ort
print("providers:", ort.get_available_providers())
PY
```

如果输出里包含 `CUDAExecutionProvider`，说明 ONNX Runtime GPU 可用。

### 1.6 冒烟测试

```bash
python test_insightface.py
```

---

## 2. 输入数据格式

### 2.1 参考图目录（推荐）

```text
input/ref_people/
  alice/
    a1.jpg
    a2.jpg
  bob/
    b1.jpg
```

- 子目录名即 `person_id/reference_id`
- 每个人目录下可以 1 张到多张参考图

### 2.2 post 图片目录

```text
input/post/
  post_1001/
    0.jpg
    1.jpg
  post_2002/
    a.jpg
```

- 第一层目录名即 `post_id`
- 子文件为该 post 的多张图片

### 2.3 关联表 `pairs.csv`

```csv
person_id,post_id
alice,post_1001
alice,post_2002
bob,post_1001
```

- 列名支持：`person_id` 或 `reference_id`
- 只有出现在关联表的 `(person_id, post_id)` 会参与匹配

### 2.4 推荐：预构建路径 Manifest（避免每次遍历目录）

可用 `extract_pairs_from_parquet.py` 一次性同时产出：

- `pairs.csv`（关系层）
- `ref_images_manifest.parquet`（`reference_id -> reference_image_path`）
- `post_images_manifest.parquet`（`post_id -> post_image_id/post_image_path`）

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

`--manifest-scope` 说明：

- `pair-targeted`（推荐）：只为有效 pair 涉及到的 `reference_id/post_id` 生成清单。
- `all-folders`：全量扫描根目录下所有一级子目录，生成全量清单。

---

## 3. 使用方式

### 3.0 按配置区直接跑（无需长 CLI）

1) 先改 `extract_pairs_from_parquet.py` 顶部 `CONFIG`（links/ref/post 路径与输出路径）。

2) 直接执行：

```bash
python extract_pairs_from_parquet.py
```

3) 再改 `batch_face_match.py` 顶部 `CONFIG`（推荐填 `references_manifest_parquet`、`post_images_manifest_parquet`、`pairs_csv`）。

4) 直接执行：

```bash
python batch_face_match.py
```

## 3.1 一键运行（按脚本内配置区）

先编辑 `batch_face_match.py` 顶部 `CONFIG`，然后执行：

```bash
python batch_face_match.py
```

### 3.2 CLI 运行（推荐用于生产）

#### 全流程（检测缓存 + 离线匹配）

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

#### 全流程（使用 Manifest，避免目录遍历）

```bash
python batch_face_match.py \
  --run-mode full \
  --references-manifest-parquet input/ref_images_manifest.parquet \
  --post-images-manifest-parquet input/post_images_manifest.parquet \
  --pairs-csv input/pairs.csv \
  --output-root output/match_results \
  --cache-root output/post_face_cache \
  --state-db output/runtime_state.sqlite3 \
  --reference-scope active-posts \
  --reference-cache \
  --no-emit-post-no-images-rows
```

#### 仅缓存阶段

```bash
python batch_face_match.py --run-mode cache-post-faces
```

#### 仅离线匹配阶段

```bash
python batch_face_match.py \
  --run-mode match-from-cache \
  --cache-input-root output/post_face_cache/20260212/run_20260212_001759
```

---

## 4. 输出结构

### 4.1 匹配结果（Parquet）

```text
output/match_results/
  20260212/
    run_20260212_001759/
      match_20260212_part_000001.parquet
      _manifest.json
```

### 4.2 post 人脸缓存（Parquet）

```text
output/post_face_cache/
  20260212/
    run_20260212_001759/
      post_bucket/
        0000/
          cache_20260212_part_000001.parquet
          _manifest.json
```

---

## 5. 断点续跑与幂等

- 默认开启 `--resume`
- 状态库：`--state-db output/runtime_state.sqlite3`
- 同输入/同配置/同状态库可断点继续
- 修改了关键配置后，建议：
  1) 使用新的 `--state-db`
  2) 或加 `--no-resume` 从头跑

---

## 6. 多 GPU 说明（单机 4 卡）

- `--gpu-device-ids 0,1,2,3`：指定可用卡
- `--gpu-task-split post-hash`：按 `post_id` 哈希预分片（推荐）
- `--gpu-task-split round-robin`：轮询分片
- `--gpu-result-queue-size`：worker 到写线程的有界队列

实现策略：

- 启动前先完成任务分片分配
- 每个 GPU worker 使用独立模型实例
- 主线程统一落盘与状态更新，避免竞态写入

---

## 7. 常见问题

### 7.1 看不到 `CUDAExecutionProvider`

- 请先确认 `nvidia-smi` 正常
- 检查 CUDA/cuDNN 与 `onnxruntime-gpu` 版本兼容
- 检查 `nvcc --version` 和 `ldconfig -p | grep cudnn` 是否正常
- 当前脚本会在 GPU 不可用时告警并降级到 CPU

### 7.2 指定了不存在的 GPU（如 `Invalid device ID`）

- 用 `nvidia-smi -L` 查看实际卡号
- 调整 `--gpu-device-ids`，例如机器只有 1 张卡就用 `0`

### 7.3 需要 CPU-only 运行

```bash
python -m pip install -r requirements-cpu.txt
```

脚本可在 CPU 模式运行，但吞吐会显著下降。

---

## 8. 关键脚本

- `batch_face_match.py`：主批处理脚本（推荐）
- `face_compare.py`：单参考图对比脚本
- `download_images.py`：下载辅助脚本
- `test_insightface.py`：环境与模型加载检查
- `extract_pairs_from_parquet.py`：从 mapping parquet 生成 `pairs.csv` 与可选 manifest

配置文档：

- `docs/batch_face_match_config.md`
- `docs/extract_pairs_from_parquet_config.md`
