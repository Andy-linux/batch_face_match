"""
人脸识别比对脚本
用法：
  python face_compare.py <参考图> <输入目录>
  python face_compare.py input/target/query.jpg input/post/

  自动递归扫描输入目录下所有子目录的图片，
  输出到 output/ 目录，保持与输入目录相同的子目录结构。

例：
  输入:  input/post/15158313/0.jpg
  输出:  output/post/15158313/0_compared.jpg
"""

import sys
import os
import glob
import time
import numpy as np
import cv2
import onnxruntime as ort

# 预加载 CUDA/cuDNN
ort.preload_dlls(cuda=True, cudnn=True, directory="")

import insightface
from insightface.app import FaceAnalysis
from numpy.linalg import norm


# ============ 配置 ============
THRESHOLD_CONFIRM = 0.20   # 高于此值 → 确认同一人
THRESHOLD_SUSPECT = 0.15   # 高于此值 → 疑似同一人
DET_SIZE = (640, 640)
DET_THRESH = 0.3           # 人脸检测置信度阈值（默认0.5，降低可检出侧脸）
OUTPUT_ROOT = "output"
# ==============================


def cosine_sim(e1, e2):
    """计算余弦相似度"""
    return float(np.dot(e1, e2) / (norm(e1) * norm(e2)))


def init_model():
    """初始化 InsightFace 模型"""
    app = FaceAnalysis(
        name="buffalo_l",
        providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    app.prepare(ctx_id=0, det_size=DET_SIZE, det_thresh=DET_THRESH)
    return app


def get_faces(app, img_path, pad_small=False):
    """从图片中检测所有人脸并返回
    pad_small: 对小图/特写图加 padding，防止人脸占满画面导致检测失败
    """
    img = cv2.imread(img_path)
    if img is None:
        print(f"  ❌ 无法读取图片: {img_path}")
        return None, None

    if pad_small:
        h, w = img.shape[:2]
        # 对小于 640 或人脸可能占满画面的图，四周加 padding
        if max(h, w) < 640:
            pad = max(h, w) // 2
            img_padded = cv2.copyMakeBorder(
                img, pad, pad, pad, pad,
                cv2.BORDER_CONSTANT, value=(0, 0, 0)
            )
            faces = app.get(img_padded)
            if len(faces) == 0:
                # padding 不够大，用更大的 padding 再试
                pad = max(h, w)
                img_padded = cv2.copyMakeBorder(
                    img, pad, pad, pad, pad,
                    cv2.BORDER_CONSTANT, value=(0, 0, 0)
                )
                faces = app.get(img_padded)
            return img, faces

    faces = app.get(img)
    return img, faces


def draw_result(img, face, sim, label, color):
    """在图片上绘制比对结果"""
    bbox = face.bbox.astype(int)
    cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
    text = f"{label} {sim:.2f}"
    tx, ty = bbox[0], max(bbox[1] - 24, 0)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (tx, ty - th - 4), (tx + tw, ty + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def compare(app, query_embedding, target_path, input_root):
    """比对参考人脸与目标图中的人脸
    query_embedding: 参考人脸的特征向量（预先提取，避免重复计算）
    input_root: 输入根目录，用于计算输出相对路径
    """
    # 检测目标图
    target_img, target_faces = get_faces(app, target_path)
    if target_faces is None:
        return None
    if len(target_faces) == 0:
        print(f"  No face detected")
        return None

    print(f"  {len(target_faces)} face(s)")

    match_found = False
    for i, face in enumerate(target_faces):
        sim = cosine_sim(query_embedding, face.embedding)

        if sim >= THRESHOLD_CONFIRM:
            label = "MATCH"
            color = (0, 255, 0)  # green
            match_found = True
        elif sim >= THRESHOLD_SUSPECT:
            label = "MAYBE"
            color = (0, 255, 255)  # yellow
        else:
            label = "NO"
            color = (0, 0, 255)  # red

        bbox = face.bbox.astype(int)
        print(f"  Face {i+1}: sim={sim:.4f}  {label}  "
              f"pos=({bbox[0]},{bbox[1]})->({bbox[2]},{bbox[3]})")

        draw_result(target_img, face, sim, label, color)

    # 保存标注结果到 output/ 目录（保留相对于 input_root 的子目录结构）
    rel_path = os.path.relpath(target_path, input_root)
    base = os.path.splitext(rel_path)[0]
    output_path = os.path.join(OUTPUT_ROOT, f"{base}_compared.jpg")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, target_img)
    print(f"  -> {output_path}")

    return match_found


def collect_images(root_dir):
    """递归扫描目录下所有图片文件"""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if os.path.splitext(fname)[1].lower() in exts:
                if "_compared" not in fname:
                    files.append(os.path.join(dirpath, fname))
    return sorted(files)


def main():
    if len(sys.argv) < 3:
        print("=" * 60)
        print("Face Compare")
        print("=" * 60)
        print("\nUsage:")
        print("  python face_compare.py <query_image> <input_dir>")
        print("\nExample:")
        print("  python face_compare.py input/target/face.jpg input/post/")
        print(f"\nOutput will be saved to: {OUTPUT_ROOT}/")
        return

    query_path = sys.argv[1]
    input_dir = sys.argv[2]

    print("=" * 60)
    print("Face Compare")
    print("=" * 60)

    if not os.path.exists(query_path):
        print(f"ERROR: Query image not found: {query_path}")
        sys.exit(1)
    if not os.path.exists(input_dir):
        print(f"ERROR: Input directory not found: {input_dir}")
        sys.exit(1)

    # 初始化模型
    t0 = time.time()
    app = init_model()
    print(f"Model loaded in {time.time()-t0:.2f}s")

    # 预提取参考人脸特征（只做一次）
    print(f"\nQuery: {query_path}")
    query_img, query_faces = get_faces(app, query_path, pad_small=True)
    if query_faces is None or len(query_faces) == 0:
        print(f"ERROR: No face detected in query image: {query_path}")
        sys.exit(1)
    query_face = max(query_faces, key=lambda f: f.det_score)
    query_embedding = query_face.embedding
    print(f"Query face confidence: {query_face.det_score:.4f}")

    # 收集所有图片
    if os.path.isfile(input_dir):
        # 兼容单文件模式
        files = [input_dir]
        input_root = os.path.dirname(input_dir) or "."
    else:
        files = collect_images(input_dir)
        input_root = input_dir

    print(f"Input: {input_dir} ({len(files)} images)\n")

    # 遍历处理
    match_count = 0
    total_count = 0
    t1 = time.time()

    # 按子目录分组显示
    current_dir = None
    for idx, fpath in enumerate(files, 1):
        fdir = os.path.dirname(fpath)
        if fdir != current_dir:
            current_dir = fdir
            rel = os.path.relpath(fdir, input_root)
            print(f"--- {rel}/ ---")

        fname = os.path.basename(fpath)
        print(f"[{idx}/{len(files)}] {fname}")
        result = compare(app, query_embedding, fpath, input_root)
        total_count += 1
        if result:
            match_count += 1
        print()

    elapsed = time.time() - t1
    print("=" * 60)
    print(f"Done! {total_count} images, {match_count} matched")
    print(f"Time: {elapsed:.2f}s  Avg: {elapsed/max(total_count,1)*1000:.1f}ms/img")
    print(f"Output: {os.path.abspath(OUTPUT_ROOT)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
