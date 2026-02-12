# AGENTS.md

Guide for coding agents working in this repository.

## 1) Repository Purpose
This is a Python face-matching workspace built around InsightFace.

Primary scripts:
- `batch_face_match.py`: batch pipeline for CSV inputs and Parquet outputs.
- `face_compare.py`: CLI script that compares one reference against image files/folders.
- `download_images.py`: helper script for pulling image sets to local folders.
- `test_insightface.py`: environment, provider, and model smoke-check script.

Data and docs:
- `docs/examples/*.csv`: small runnable example inputs.
- `docs/architecture_report.md`: design notes and usage details.
- `input/`, `output/`: runtime artifacts, not source code.

## 2) Cursor/Copilot Rule Files
Checked locations:
- `.cursorrules`
- `.cursor/rules/`
- `.github/copilot-instructions.md`

Current status:
- No Cursor or Copilot rule files were found.
- If these files are added later, follow them as high-priority local instructions.

## 3) Environment and Dependencies
Python:
- Target Python: 3.10.x (workspace currently uses 3.10.8).

Runtime dependencies inferred from imports:
- `insightface`
- `onnxruntime` or `onnxruntime-gpu`
- `opencv-python`
- `numpy`
- `pyarrow` (required for parquet output in `batch_face_match.py`)
- `requests` (used by `download_images.py`)

Recommended dev tools: `pytest`, `ruff`, `black`, `mypy`

Bootstrap example:
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install insightface onnxruntime-gpu opencv-python numpy pyarrow requests
python -m pip install pytest ruff black mypy
```

CUDA provider may be unavailable on some machines; CPU fallback is expected.

## 4) Build, Lint, and Test Commands
There is no package build system (`pyproject.toml` / `setup.py` absent).
Use the command set below as the default verification workflow.

### 4.1 Fast syntax/sanity checks
```bash
python -m py_compile batch_face_match.py face_compare.py download_images.py test_insightface.py
```

### 4.2 Lint and formatting (recommended)
```bash
python -m ruff check batch_face_match.py face_compare.py download_images.py test_insightface.py
python -m black --check batch_face_match.py face_compare.py download_images.py test_insightface.py
```

Optional auto-fix:
```bash
python -m ruff check --fix batch_face_match.py face_compare.py download_images.py test_insightface.py
python -m black batch_face_match.py face_compare.py download_images.py test_insightface.py
```

### 4.3 Type checking (best effort)
```bash
python -m mypy batch_face_match.py
```

### 4.4 Tests and smoke runs
Primary smoke test:
```bash
python test_insightface.py
```

Batch smoke run with sample CSVs:
```bash
python batch_face_match.py --references-csv docs/examples/references.csv --post-images-csv docs/examples/post_images.csv --pairs-csv docs/examples/pairs.csv --output-parquet output/test_results.parquet --output-meta-json output/test_meta.json
```

Single-test guidance (important):
- This repo is script-driven more than pytest-driven.
- For one focused check, run the exact script you changed.
- Example: `python test_insightface.py`.
- If pytest tests are added later, run a single case with:
```bash
python -m pytest path/to/test_file.py::test_case_name -q
```

## 5) Code Style Guidelines
### Imports
- Group imports: standard library, third-party, then local.
- Prefer explicit imports; avoid wildcard imports.
- Keep imports used; remove dead imports quickly.

### Formatting
- Follow PEP 8 with readable lines (88-100 chars target).
- Keep formatting compatible with `black`.
- Use f-strings for new interpolation.

### Types and data modeling
- Add type hints to new/edited functions.
- Use common concrete types (`Path`, `Sequence`, `Tuple`, `Optional`, `np.ndarray`).
- Prefer dataclasses for structured records (`DetectPass`, `ReferenceInfo` patterns).
- Convert NumPy scalars to Python scalars before JSON/Parquet serialization.

### Naming conventions
- Functions/variables: `snake_case`.
- Classes/dataclasses: `PascalCase`.
- Constants: `UPPER_SNAKE_CASE`.
- CLI flags: kebab-case (`--det-thresh`); parser vars: snake_case (`det_thresh`).

### Paths and I/O
- Prefer `pathlib.Path` for path resolution/joining.
- Resolve relative paths against an explicit base (`--path-base`) for batch flows.
- Open text files with explicit encoding (`utf-8` / `utf-8-sig` for CSV compatibility).
- Ensure output directories exist with `mkdir(parents=True, exist_ok=True)`.

### Error handling
- Validate CLI arguments early; fail fast with clear `ValueError` messages.
- In batch loops, emit per-item errors instead of crashing entire runs.
- Preserve machine-readable fields (`error_code`, `error_message`) in outputs.
- Avoid broad `except Exception` unless guarding optional dependencies or accelerators.

### Logging and reproducibility
- Keep CLI logs concise and operational.
- Emit periodic progress for long runs (`--log-every-images`).
- Print final summary counts (images, rows, decisions).
- Keep ordering deterministic where practical (sort IDs/collections).
- Keep threshold/config values explicit in metadata.

## 6) Change-Specific Validation Expectations
If you edit `batch_face_match.py`:
- Run `python -m py_compile batch_face_match.py`.
- Run one sample batch command from `docs/examples/*.csv`.
- Confirm parquet and metadata outputs are produced cleanly.

If you edit `face_compare.py`:
- Run `python -m py_compile face_compare.py`.
- Run one small compare command (single image or folder).
- Verify `_compared` outputs are written under `output/`.

If you edit provider/model setup logic:
- Run `python test_insightface.py` and verify provider/model load behavior.
