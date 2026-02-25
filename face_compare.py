"""
Face compare utility for quick simulation.

Usage:
  python face_compare.py <query_image> <input_dir>
  python face_compare.py input/target/query.jpg input/post/

This script reads thresholds and detection settings from batch_face_match.py CONFIG
to keep test behavior aligned with the main pipeline.
"""

from __future__ import annotations

import os
import sys
import time
import argparse
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort
from insightface.app import FaceAnalysis
from insightface.app.common import Face
from numpy.linalg import norm

from batch_face_match import (
    CONFIG,
    build_detect_passes,
    decision_from_similarity,
    detect_faces_with_strategy,
    detect_reference_faces_with_fallback,
    init_model,
    parse_det_sizes,
    parse_float_list,
)

try:
    ort.preload_dlls(cuda=True, cudnn=True, directory="")
except Exception:
    pass


CFG_MODEL = CONFIG["model"]
CFG_DECISION = CONFIG["decision"]

MATCH_THRESHOLD = float(CFG_DECISION["match_threshold"])
SUSPECT_THRESHOLD = float(CFG_DECISION["suspect_threshold"])
EMIT_ALL_FACES = bool(CFG_DECISION["emit_all_faces"])

DET_SIZES = parse_det_sizes(str(CFG_MODEL["det_sizes"]))
DET_MODE = str(CFG_MODEL["det_mode"])
DET_THRESH = float(CFG_MODEL["det_thresh"])
DET_THRESH_FALLBACK = float(CFG_MODEL["det_thresh_fallback"])
ENABLE_FLIP_PASS = bool(CFG_MODEL["enable_flip_pass"])
MAX_FACES_PER_IMAGE = int(CFG_MODEL["max_faces_per_image"])
DEDUPE_IOU = float(CFG_MODEL["dedupe_iou"])
MIN_FACE_AREA_RATIO = float(CFG_MODEL["min_face_area_ratio"])
MAX_BBOX_ASPECT = float(CFG_MODEL["max_bbox_aspect"])
REFERENCE_DET_THRESH = float(CFG_MODEL["reference_det_thresh"])
REFERENCE_PAD_RATIOS = parse_float_list(str(CFG_MODEL["reference_pad_ratios"]))
REFERENCE_SMALL_SIDE_THRESHOLD = int(CFG_MODEL["reference_small_side_threshold"])
REFERENCE_AGG = str(CFG_MODEL["reference_agg"])
SUPPORTED_REFERENCE_AGGS = ("mean", "max")
if REFERENCE_AGG not in SUPPORTED_REFERENCE_AGGS:
    raise ValueError(
        f"Invalid reference_agg '{REFERENCE_AGG}' in CONFIG; supported values are {SUPPORTED_REFERENCE_AGGS}"
    )
MODEL_PACK = str(CFG_MODEL["model_pack"])
MODEL_ROOT = str(CFG_MODEL["model_root"])

OUTPUT_ROOT = "output"


def build_runtime_args() -> argparse.Namespace:
    return argparse.Namespace(
        det_mode=DET_MODE,
        max_faces_per_image=MAX_FACES_PER_IMAGE,
        dedupe_iou=DEDUPE_IOU,
        min_face_area_ratio=MIN_FACE_AREA_RATIO,
        max_bbox_aspect=MAX_BBOX_ASPECT,
        reference_det_thresh=REFERENCE_DET_THRESH,
        reference_pad_ratios=REFERENCE_PAD_RATIOS,
        reference_small_side_threshold=REFERENCE_SMALL_SIDE_THRESHOLD,
    )


def init_compare_model() -> FaceAnalysis:
    return init_model(
        model_pack=MODEL_PACK,
        model_root=MODEL_ROOT,
        first_det_size=DET_SIZES[0],
        det_thresh=DET_THRESH,
        cuda_device_id=0,
        allow_cpu_fallback=True,
    )


def get_faces(
    app: FaceAnalysis,
    img_path: str,
    detect_passes: Sequence,
    runtime_args: argparse.Namespace,
    is_reference: bool,
) -> Tuple[Optional[np.ndarray], Optional[List[Face]]]:
    img = cv2.imread(img_path)
    if img is None:
        print(f"  ERROR: cannot read image: {img_path}")
        return None, None

    if is_reference:
        faces = detect_reference_faces_with_fallback(app, img, detect_passes, runtime_args)
    else:
        faces = detect_faces_with_strategy(
            app=app,
            image_bgr=img,
            detect_passes=detect_passes,
            detect_mode=runtime_args.det_mode,
            max_faces_per_image=runtime_args.max_faces_per_image,
            dedupe_iou=runtime_args.dedupe_iou,
            min_face_area_ratio=runtime_args.min_face_area_ratio,
            max_bbox_aspect=runtime_args.max_bbox_aspect,
        )
    return img, faces


def get_draw_color(label: str) -> Tuple[int, int, int]:
    if label == "MATCH":
        return (40, 200, 40)
    if label == "MAYBE":
        return (0, 215, 255)
    if label == "NO_MATCH":
        return (60, 60, 230)
    return (220, 180, 60)


def draw_result(
    img: np.ndarray,
    bbox: np.ndarray,
    label: str,
    color: Tuple[int, int, int],
    similarity: Optional[float] = None,
) -> None:
    cv2.rectangle(img, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
    text = label if similarity is None else f"{label} {similarity:.3f}"
    tx, ty = int(bbox[0]), max(int(bbox[1]) - 24, 0)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    cv2.rectangle(img, (tx, ty - th - 4), (tx + tw, ty + 2), (0, 0, 0), -1)
    cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)


def compare(
    app: FaceAnalysis,
    query_embeddings: np.ndarray,
    query_norms: np.ndarray,
    target_path: str,
    input_root: str,
    detect_passes: Sequence,
    runtime_args: argparse.Namespace,
) -> Optional[bool]:
    target_img, target_faces = get_faces(
        app=app,
        img_path=target_path,
        detect_passes=detect_passes,
        runtime_args=runtime_args,
        is_reference=False,
    )
    if target_img is None or target_faces is None:
        return None
    if len(target_faces) == 0:
        print("  No face detected")
        return None

    print(f"  {len(target_faces)} face(s)")

    scored_faces: List[Tuple[int, Face, np.ndarray, float, str]] = []
    for index, face in enumerate(target_faces):
        embedding_value = getattr(face, "embedding", None)
        bbox_value = getattr(face, "bbox", None)
        if embedding_value is None or bbox_value is None or len(bbox_value) < 4:
            continue

        embedding = np.asarray(embedding_value, dtype=np.float32)
        if embedding.ndim != 1 or embedding.size == 0:
            continue

        face_norm = float(norm(embedding))
        if face_norm <= 0:
            continue

        denom = query_norms * face_norm
        valid = denom > 0
        if not np.any(valid):
            continue

        dots = query_embeddings @ embedding
        similarities = np.full(query_embeddings.shape[0], -1.0, dtype=np.float32)
        similarities[valid] = dots[valid] / denom[valid]

        if REFERENCE_AGG == "mean":
            similarity = float(np.mean(similarities[valid]))
        elif REFERENCE_AGG == "max":
            similarity = float(np.max(similarities[valid]))
        else:
            raise ValueError(
                f"Unsupported REFERENCE_AGG: {REFERENCE_AGG!r}. "
                f"Supported values are: {', '.join(SUPPORTED_REFERENCE_AGGS)}."
            )

        decision = decision_from_similarity(
            similarity,
            match_threshold=MATCH_THRESHOLD,
            suspect_threshold=SUSPECT_THRESHOLD,
        )
        bbox = np.asarray(bbox_value[:4], dtype=np.int32)
        scored_faces.append((index, face, bbox, similarity, decision))

    if not scored_faces:
        print("  No valid face embedding")
        return None

    if EMIT_ALL_FACES:
        selected = scored_faces
    else:
        selected = [max(scored_faces, key=lambda item: item[3])]
    selected_indexes = {item[0] for item in selected}

    match_found = False
    for index, _face, bbox, similarity, decision in scored_faces:
        marker = "*" if index in selected_indexes else " "
        print(
            f"{marker} Face {index + 1}: sim={similarity:.4f}  {decision}  "
            f"pos=({bbox[0]},{bbox[1]})->({bbox[2]},{bbox[3]})"
        )
        if index in selected_indexes:
            draw_result(target_img, bbox, decision, get_draw_color(decision), similarity)
            if decision == "MATCH":
                match_found = True
        else:
            draw_result(target_img, bbox, "DET", get_draw_color("DET"))

    rel_path = os.path.relpath(target_path, input_root)
    base = os.path.splitext(rel_path)[0]
    output_path = os.path.join(OUTPUT_ROOT, f"{base}_compared.jpg")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    cv2.imwrite(output_path, target_img)
    print(f"  -> {output_path}")
    return match_found


def collect_images(root_dir: str) -> List[str]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    files: List[str] = []
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            suffix = os.path.splitext(fname)[1].lower()
            if suffix in exts and "_compared" not in fname:
                files.append(os.path.join(dirpath, fname))
    return sorted(files)


def main() -> None:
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

    runtime_args = build_runtime_args()
    detect_passes = build_detect_passes(
        det_sizes=DET_SIZES,
        det_thresh=DET_THRESH,
        det_thresh_fallback=DET_THRESH_FALLBACK,
        enable_flip=ENABLE_FLIP_PASS,
    )

    print(
        "Loaded from batch_face_match.py CONFIG: "
        f"match={MATCH_THRESHOLD}, suspect={SUSPECT_THRESHOLD}, "
        f"det_mode={DET_MODE}, det_thresh={DET_THRESH}, "
        f"det_thresh_fallback={DET_THRESH_FALLBACK}, emit_all_faces={EMIT_ALL_FACES}"
    )

    t0 = time.time()
    app = init_compare_model()
    print(f"Model loaded in {time.time() - t0:.2f}s")

    print(f"\nQuery: {query_path}")
    _, query_faces = get_faces(
        app=app,
        img_path=query_path,
        detect_passes=detect_passes,
        runtime_args=runtime_args,
        is_reference=True,
    )
    if query_faces is None or len(query_faces) == 0:
        print(f"ERROR: No face detected in query image: {query_path}")
        sys.exit(1)

    query_face = max(query_faces, key=lambda f: float(getattr(f, "det_score", 0.0) or 0.0))
    query_embedding_value = getattr(query_face, "embedding", None)
    if query_embedding_value is None:
        print(f"ERROR: Query face has no embedding: {query_path}")
        sys.exit(1)

    query_embedding = np.asarray(query_embedding_value, dtype=np.float32)
    query_embeddings = np.expand_dims(query_embedding, axis=0)
    query_norms = np.asarray([float(norm(query_embedding))], dtype=np.float32)
    if float(query_norms[0]) <= 0:
        print("ERROR: Query embedding norm is zero")
        sys.exit(1)

    query_det_score = float(getattr(query_face, "det_score", 0.0) or 0.0)
    print(f"Query face confidence: {query_det_score:.4f}")

    if os.path.isfile(input_dir):
        files = [input_dir]
        input_root = os.path.dirname(input_dir) or "."
    else:
        files = collect_images(input_dir)
        input_root = input_dir
    print(f"Input: {input_dir} ({len(files)} images)\n")

    match_count = 0
    total_count = 0
    t1 = time.time()

    current_dir = None
    for idx, file_path in enumerate(files, 1):
        file_dir = os.path.dirname(file_path)
        if file_dir != current_dir:
            current_dir = file_dir
            rel = os.path.relpath(file_dir, input_root)
            print(f"--- {rel}/ ---")

        print(f"[{idx}/{len(files)}] {os.path.basename(file_path)}")
        result = compare(
            app=app,
            query_embeddings=query_embeddings,
            query_norms=query_norms,
            target_path=file_path,
            input_root=input_root,
            detect_passes=detect_passes,
            runtime_args=runtime_args,
        )
        total_count += 1
        if result:
            match_count += 1
        print()

    elapsed = time.time() - t1
    print("=" * 60)
    print(f"Done! {total_count} images, {match_count} matched")
    print(f"Time: {elapsed:.2f}s  Avg: {elapsed / max(total_count, 1) * 1000:.1f}ms/img")
    print(f"Output: {os.path.abspath(OUTPUT_ROOT)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
