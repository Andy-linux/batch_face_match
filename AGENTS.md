# AGENTS.md

Practical instructions for coding agents working in this repository.

## 1) Project Map
This is a script-first InsightFace workspace for large-scale face matching.

Primary scripts:
- `batch_face_match.py`: main pipeline (`cache-post-faces`, `match-from-cache`, `full`) plus optional `annotate` and cache detection summary output.
- `build_url_inputs_from_metadata.py`: builds URL-mode `pairs.csv` + manifests.
- `extract_pairs_from_parquet.py`: extracts `pairs.csv` from parquet link sources.
- `face_compare.py`: local comparison utility aligned with pipeline thresholds.
- `test_insightface.py`: runtime/provider/model smoke test.
- `download_images.py`: legacy downloader helper (non-core path).

Supporting paths:
- `docs/`: architecture/config/performance docs.
- `docs/examples/*.csv`: sample runnable inputs.
- `input/`, `output/`: runtime artifacts, not source code.

## 2) Cursor / Copilot Rules
Checked locations:
- `.cursorrules`
- `.cursor/rules/`
- `.github/copilot-instructions.md`

Current status:
- No Cursor or Copilot rule files are present.
- If they appear later, treat them as higher-priority local instructions.

## 3) Environment Setup
Baseline:
- Python `3.10` expected.
- No package build config (`pyproject.toml` / `setup.py`) is present.

Create environment:
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

Install dependencies:
```bash
# GPU runtime
python -m pip install -r requirements.txt

# CPU fallback runtime
python -m pip install -r requirements-cpu.txt

# Optional dev tooling
python -m pip install pytest ruff black mypy
```

## 4) Build, Lint, and Test Commands
No formal build pipeline exists. Use syntax + lint + smoke checks as the gate.

### 4.1 Syntax checks
```bash
python -m py_compile batch_face_match.py build_url_inputs_from_metadata.py extract_pairs_from_parquet.py face_compare.py test_insightface.py download_images.py
```

### 4.2 Lint / formatting
```bash
python -m ruff check .
python -m black --check .
```

Auto-fix (optional):
```bash
python -m ruff check --fix .
python -m black .
```

### 4.3 Type check (best effort)
```bash
python -m mypy batch_face_match.py build_url_inputs_from_metadata.py extract_pairs_from_parquet.py face_compare.py test_insightface.py
```

### 4.4 Smoke tests
```bash
python test_insightface.py --skip-gpu-probe
python test_insightface.py --gpu-device-ids 0 --require-cuda
```

### 4.5 Pipeline smoke run (sample data)
```bash
python batch_face_match.py --run-mode full --references-csv docs/examples/references.csv --post-images-csv docs/examples/post_images.csv --pairs-csv docs/examples/pairs.csv --output-root output/test_match_results --cache-root output/test_post_face_cache --state-db output/test_runtime_state.sqlite3
```

### 4.6 Single-test guidance (important)
There are currently no pytest-style unit tests in this repository.

For a single focused validation, run the smallest script-level check tied to your change:
- `python -m py_compile batch_face_match.py`
- `python test_insightface.py --skip-gpu-probe`
- `python build_url_inputs_from_metadata.py --help`
- `python extract_pairs_from_parquet.py --help`
- `python face_compare.py --help`

If pytest tests are added later, run one case with:
```bash
python -m pytest path/to/test_file.py::test_case_name -q
```

## 5) Code Style Guidelines

### Imports
- Keep `from __future__ import annotations` in core scripts.
- Group imports: standard library, third-party, local.
- Prefer explicit imports; avoid wildcard imports.
- Optional dependencies may use guarded `try/except` with sentinel `None`.

### Formatting
- Follow PEP 8 and keep code `black`-compatible.
- Prefer readable multiline statements over dense one-liners.
- Preserve structured `CONFIG` sections (`inputs`, `pipeline`, `output`, `io`, `model`, `decision`).
- Keep trailing commas in multiline literals for stable diffs.

### Types and data
- Add type hints to all new/modified functions.
- Prefer consistent typing primitives: `Path`, `List`, `Dict`, `Sequence`, `Optional`, `Tuple`.
- Use dataclasses for structured runtime records/stats.
- Use `np.asarray(..., dtype=np.float32)` for embedding math.
- Convert NumPy scalar values to Python scalars before JSON/parquet output.

### Naming conventions
- Functions/variables: `snake_case`.
- Classes/dataclasses: `PascalCase`.
- Constants: `UPPER_SNAKE_CASE`.
- CLI flags: kebab-case; argparse fields: snake_case.
- Preserve canonical IDs exactly: `reference_id`, `person_id`, `post_id`, `image_id`.

### Paths and I/O
- Use `pathlib.Path` for path handling.
- Resolve user paths with `.expanduser().resolve()` when appropriate.
- Respect `--path-base` semantics used by `batch_face_match.py`.
- Read CSV with `encoding="utf-8-sig"` and `newline=""`.
- Write CSV with explicit encoding/newline and ensure parent dirs exist.
- Prefer batched parquet reads/writes for large datasets.

### Resume / state handling
- Keep `input_key` and `stage_key` logic consistent when adding config fields.
- Scope stage resets narrowly; reset only impacted stage state.
- When stage reset invalidates run-local parquet outputs, remove stale files for that run prefix.

### Error handling
- Normalize optional string args first (see `clean_optional_text` pattern).
- Raise `ValueError` with actionable messages for invalid CLI/config/schema input.
- Fail fast on invariants; keep per-item failure handling in batch loops.
- Avoid broad `except Exception` except for optional runtime integrations.

### Logging and docs
- Use concise operational `print` logs with periodic progress.
- Keep summary counters/timings in terminal output and meta JSON.
- Update docs when CLI flags or schema behavior changes.
- Preserve Chinese wording in Chinese-first docs/comments.

## 6) Data Safety and Repo Hygiene
- Do not commit generated runtime artifacts from `input/`, `output/`, `.cache/`, parquet/sqlite/log outputs.
- Treat cache/state DB outputs as disposable execution state.
- Avoid destructive cleanup/reset commands unless explicitly requested.
