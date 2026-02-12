"""
InsightFace environment smoke test for batch pipeline.

Checks aligned with batch_face_match.py runtime needs:
- Python/NumPy/OpenCV/InsightFace/ONNX Runtime/PyArrow versions
- CUDA provider availability and requested GPU device probing
- SQLite WAL and Parquet read/write sanity
- Face detection + embedding inference sanity
"""

from __future__ import annotations

import argparse
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import cv2
import insightface
import numpy as np
import onnxruntime as ort
import pyarrow as pa
import pyarrow.parquet as pq
from insightface.app import FaceAnalysis
from numpy.linalg import norm


@dataclass
class GpuProbeResult:
    device_id: int
    ok: bool
    active_providers: List[str]
    error_message: str = ""


def parse_gpu_device_ids(value: str) -> List[int]:
    device_ids: List[int] = []
    for token in value.split(","):
        token = token.strip()
        if not token:
            continue
        device_ids.append(int(token))
    if not device_ids:
        device_ids = [0]
    return list(dict.fromkeys(device_ids))


def get_nvidia_gpu_count() -> Optional[int]:
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return None

    if result.returncode != 0:
        return None

    lines = [line for line in result.stdout.splitlines() if line.strip().startswith("GPU ")]
    return len(lines)


def get_active_providers(app: FaceAnalysis) -> List[str]:
    try:
        return [str(item) for item in app.det_model.session.get_providers()]
    except Exception:
        return []


def build_face_app(
    model_pack: str,
    model_root: str,
    det_size: int,
    det_thresh: float,
    cuda_device_id: Optional[int] = None,
    allow_cpu_fallback: bool = True,
) -> FaceAnalysis:
    available = ort.get_available_providers()
    use_cuda = cuda_device_id is not None and "CUDAExecutionProvider" in available

    if use_cuda:
        device_id = int(cuda_device_id if cuda_device_id is not None else 0)
        providers: List[object] = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": str(device_id),
                },
            )
        ]
        if allow_cpu_fallback:
            providers.append("CPUExecutionProvider")
        ctx_id = device_id
    else:
        providers = ["CPUExecutionProvider"]
        ctx_id = -1

    app = FaceAnalysis(
        name=model_pack,
        root=model_root,
        providers=providers,
        allowed_modules=["detection", "recognition"],
    )
    app.prepare(ctx_id=ctx_id, det_size=(det_size, det_size), det_thresh=det_thresh)
    return app


def probe_gpu_device(
    model_pack: str,
    model_root: str,
    det_size: int,
    det_thresh: float,
    device_id: int,
) -> GpuProbeResult:
    try:
        app = build_face_app(
            model_pack=model_pack,
            model_root=model_root,
            det_size=det_size,
            det_thresh=det_thresh,
            cuda_device_id=device_id,
            allow_cpu_fallback=True,
        )
        active = get_active_providers(app)
        if "CUDAExecutionProvider" in active:
            return GpuProbeResult(device_id=device_id, ok=True, active_providers=active)
        return GpuProbeResult(
            device_id=device_id,
            ok=False,
            active_providers=active,
            error_message=f"CUDA provider not active, providers={active}",
        )
    except Exception as exc:
        return GpuProbeResult(
            device_id=device_id,
            ok=False,
            active_providers=[],
            error_message=str(exc),
        )


def smoke_test_storage() -> tuple[bool, str]:
    try:
        with tempfile.TemporaryDirectory(prefix="insightface_smoke_") as temp_dir:
            root = Path(temp_dir)

            table = pa.table({"id": [1, 2], "status": ["ok", "ready"]})
            parquet_path = root / "smoke.parquet"
            pq.write_table(table, parquet_path)
            loaded = pq.read_table(parquet_path)
            if loaded.num_rows != 2:
                return False, f"unexpected parquet row count: {loaded.num_rows}"

            sqlite_path = root / "state.sqlite3"
            conn = sqlite3.connect(str(sqlite_path))
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("CREATE TABLE IF NOT EXISTS t (id INTEGER PRIMARY KEY, value TEXT)")
            conn.execute("INSERT INTO t(value) VALUES (?)", ("ok",))
            row = conn.execute("SELECT COUNT(*) FROM t").fetchone()
            conn.close()
            if row is None or int(row[0]) != 1:
                return False, "sqlite WAL sanity check failed"
    except Exception as exc:
        return False, str(exc)
    return True, ""


def smoke_test_inference(app: FaceAnalysis) -> tuple[bool, str]:
    test_img_path = (
        Path(insightface.__file__).resolve().parent / "data" / "images" / "t1.jpg"
    )

    if test_img_path.exists():
        image = cv2.imread(str(test_img_path))
        if image is None:
            return False, f"cannot read built-in test image: {test_img_path}"

        faces = app.get(image)
        print(f"  测试图: {test_img_path}")
        print(f"  检测到人脸数: {len(faces)}")

        if faces:
            first_face = faces[0]
            embedding = getattr(first_face, "embedding", None)
            if embedding is None:
                return False, "face detected but embedding is None"
            print(f"  首张人脸 embedding 维度: {embedding.shape}")
            print(f"  首张人脸 embedding 范数: {float(norm(embedding)):.4f}")
        return True, ""

    blank = np.zeros((480, 640, 3), dtype=np.uint8)
    faces = app.get(blank)
    print("  未找到内置测试图，使用空白图推理")
    print(f"  空白图检测到人脸数: {len(faces)}")
    return True, ""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="InsightFace smoke test for batch pipeline runtime requirements"
    )
    parser.add_argument("--model-pack", default="buffalo_l")
    parser.add_argument("--model-root", default=".cache/insightface")
    parser.add_argument("--det-size", type=int, default=640)
    parser.add_argument("--det-thresh", type=float, default=0.35)
    parser.add_argument("--gpu-device-ids", default="0")
    parser.add_argument(
        "--require-cuda",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Fail if CUDA provider or requested GPU probe fails",
    )
    parser.add_argument(
        "--skip-gpu-probe",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Skip per-device GPU probing",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_root = str(Path(args.model_root).resolve())
    all_ok = True

    print("=" * 72)
    print("InsightFace 批处理环境验证")
    print("=" * 72)

    print("\n[0/6] 预加载 CUDA/cuDNN 运行库...")
    try:
        ort.preload_dlls(cuda=True, cudnn=True, directory="")
        print("  [OK] preload_dlls executed")
    except Exception as exc:
        print(f"  [WARN] preload_dlls failed: {exc}")

    print("\n[1/6] 依赖与版本...")
    print(f"  Python:        {sys.version.split()[0]}")
    print(f"  NumPy:         {np.__version__}")
    print(f"  OpenCV:        {cv2.__version__}")
    print(f"  InsightFace:   {insightface.__version__}")
    print(f"  ONNX Runtime:  {ort.__version__}")
    print(f"  PyArrow:       {pa.__version__}")

    print("\n[2/6] Provider 检查...")
    providers = ort.get_available_providers()
    print(f"  可用 Providers: {providers}")

    nvidia_count = get_nvidia_gpu_count()
    if nvidia_count is None:
        print("  [WARN] 无法通过 nvidia-smi 获取 GPU 数量")
    else:
        print(f"  nvidia-smi GPU 数量: {nvidia_count}")

    requested_gpu_ids = parse_gpu_device_ids(args.gpu_device_ids)
    print(f"  请求检测 GPU: {requested_gpu_ids}")

    cuda_available = "CUDAExecutionProvider" in providers
    if not cuda_available:
        print("  [WARN] CUDAExecutionProvider 不可用")
        if args.require_cuda:
            all_ok = False
    else:
        print("  [OK] CUDAExecutionProvider 可用")

    valid_gpu_ids: List[int] = []
    if not args.skip_gpu_probe and cuda_available:
        print("\n[3/6] GPU 逐卡探测...")
        for device_id in requested_gpu_ids:
            result = probe_gpu_device(
                model_pack=args.model_pack,
                model_root=model_root,
                det_size=args.det_size,
                det_thresh=args.det_thresh,
                device_id=device_id,
            )
            if result.ok:
                valid_gpu_ids.append(device_id)
                print(
                    f"  [OK] gpu:{device_id} active providers: {result.active_providers}"
                )
            else:
                all_ok = False if args.require_cuda else all_ok
                print(f"  [WARN] gpu:{device_id} probe failed: {result.error_message}")
    elif args.skip_gpu_probe:
        print("\n[3/6] GPU 逐卡探测已跳过")
    else:
        print("\n[3/6] GPU 逐卡探测跳过（CUDA provider 不可用）")

    print("\n[4/6] 存储能力检查（Parquet + SQLite WAL）...")
    storage_ok, storage_error = smoke_test_storage()
    if storage_ok:
        print("  [OK] Parquet/SQLite WAL 可用")
    else:
        all_ok = False
        print(f"  [FAIL] 存储检查失败: {storage_error}")

    print("\n[5/6] 模型加载与推理检查...")
    inference_device: Optional[int]
    if valid_gpu_ids:
        inference_device = valid_gpu_ids[0]
        print(f"  选择 gpu:{inference_device} 做推理测试")
    else:
        inference_device = None
        print("  使用 CPU 做推理测试")

    try:
        app = build_face_app(
            model_pack=args.model_pack,
            model_root=model_root,
            det_size=args.det_size,
            det_thresh=args.det_thresh,
            cuda_device_id=inference_device,
            allow_cpu_fallback=True,
        )
        active = get_active_providers(app)
        print(f"  det_model active providers: {active}")

        if args.require_cuda and inference_device is None:
            all_ok = False
            print("  [FAIL] require-cuda=true 但未找到可用 GPU")

        infer_ok, infer_error = smoke_test_inference(app)
        if infer_ok:
            print("  [OK] 人脸检测+特征提取可用")
        else:
            all_ok = False
            print(f"  [FAIL] 推理检查失败: {infer_error}")
    except Exception as exc:
        all_ok = False
        print(f"  [FAIL] 模型加载/推理异常: {exc}")

    print("\n[6/6] 结果")
    print("-" * 72)
    if all_ok:
        print("[PASS] 环境验证通过，可运行 batch_face_match.py")
        print("建议下一步: python batch_face_match.py")
        print("-" * 72)
        return

    print("[FAIL] 环境验证未通过，请先修复上述失败项")
    print("-" * 72)
    sys.exit(1)


if __name__ == "__main__":
    main()
