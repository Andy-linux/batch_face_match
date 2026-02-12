# `extract_pairs_from_parquet.py` 配置区（`CONFIG`）说明

本文说明如何只改脚本顶部 `CONFIG`，直接执行：

```bash
python extract_pairs_from_parquet.py
```

---

## 1) 运行方式

- `CONFIG` 给 CLI 参数提供默认值。
- 你也可以临时用 CLI 覆盖某些项。
- 不需要额外 JSON/YAML 配置文件。

---

## 2) 直接运行前必改（最少）

在 `extract_pairs_from_parquet.py` 顶部 `CONFIG` 里至少确认：

- `inputs.links_parquet`
- `inputs.ref_root`
- `inputs.post_root`
- `outputs.pairs_csv`
- `outputs.ref_manifest_parquet`（可选但推荐）
- `outputs.post_manifest_parquet`（可选但推荐）

如果你不想生成 manifest，把下面两个设为 `None`：

- `outputs.ref_manifest_parquet`
- `outputs.post_manifest_parquet`

---

## 3) 配置项说明

### 3.1 `inputs`

- `inputs.links_parquet`：源映射 parquet（必填），至少包含 `model_name/post_id`（列名可改）。
- `inputs.ref_root`：参考图根目录（验证目录/生成 ref manifest 时需要）。
- `inputs.post_root`：post 图根目录（验证目录/生成 post manifest 时需要）。

### 3.2 `outputs`

- `outputs.pairs_csv`：输出 `pairs.csv`（必填）。
- `outputs.report_json`：可选统计报告。
- `outputs.ref_manifest_parquet`：可选，输出 ref 路径清单 parquet。
- `outputs.post_manifest_parquet`：可选，输出 post 路径清单 parquet。

### 3.3 `columns`

- `columns.model_column`：映射表里“人/参考单位”列名，默认 `model_name`。
- `columns.post_column`：映射表里 post 列名，默认 `post_id`。

### 3.4 `pipeline`

- `pipeline.manifest_scope`：
  - `pair-targeted`（推荐）：只扫描有效 pair 涉及的目录。
  - `all-folders`：扫描根目录下全部一级目录。
- `pipeline.validate_folders`：是否校验目录存在和图片数量。
- `pipeline.include_empty_folders`：目录存在但无图是否也算有效。
- `pipeline.dedupe_pairs`：是否按 `(person_id, post_id)` 去重。
- `pipeline.recursive_scan`：扫描目录时是否递归子目录。
- `pipeline.batch_size`、`pipeline.log_every_rows`：读取 parquet 的批大小和日志频率。

---

## 4) 推荐配置（manifest 模式）

```python
CONFIG["inputs"]["links_parquet"] = "input/model_post_links.parquet"
CONFIG["inputs"]["ref_root"] = "input/ref_people"
CONFIG["inputs"]["post_root"] = "input/post"

CONFIG["outputs"]["pairs_csv"] = "input/pairs.csv"
CONFIG["outputs"]["ref_manifest_parquet"] = "input/ref_images_manifest.parquet"
CONFIG["outputs"]["post_manifest_parquet"] = "input/post_images_manifest.parquet"
CONFIG["outputs"]["report_json"] = "output/extract_report.json"

CONFIG["pipeline"]["manifest_scope"] = "pair-targeted"
```

然后直接执行：

```bash
python extract_pairs_from_parquet.py
```

---

## 5) 与 `batch_face_match.py` 的衔接

生成完成后，在 `batch_face_match.py` 配置区使用：

- `inputs.references_manifest_parquet = "input/ref_images_manifest.parquet"`
- `inputs.post_images_manifest_parquet = "input/post_images_manifest.parquet"`
- `inputs.pairs_csv = "input/pairs.csv"`

即可直接：

```bash
python batch_face_match.py
```
