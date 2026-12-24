from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from child1_perception.detector import YOLODetector
from orchestrator.rules import SwarmRules
from orchestrator.tracker import compute_iou


def load_yolo_txt_boxes(label_path: Path, width: int, height: int) -> list[tuple[int, list[float]]]:
    """Load normalized YOLO labels (class cx cy w h) into pixel xyxy boxes."""
    if not label_path.exists():
        return []
    boxes: list[tuple[int, list[float]]] = []
    for raw in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw.strip().split()
        if len(parts) < 5:
            continue
        cls_id = int(float(parts[0]))
        cx, cy, bw, bh = (float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4]))
        x1 = max(0.0, (cx - bw / 2.0) * width)
        y1 = max(0.0, (cy - bh / 2.0) * height)
        x2 = min(float(width), (cx + bw / 2.0) * width)
        y2 = min(float(height), (cy + bh / 2.0) * height)
        if x2 > x1 and y2 > y1:
            boxes.append((cls_id, [x1, y1, x2, y2]))
    return boxes


def compute_detection_metrics(
    predictions: list[tuple[int, float, list[float]]],
    ground_truths: list[tuple[int, list[float]]],
    iou_threshold: float = 0.50,
    class_agnostic: bool = True,
) -> dict[str, float]:
    """Compute precision, recall, and AP@IoU across single- or multi-frame box sets."""
    if not ground_truths and not predictions:
        return {"precision": 1.0, "recall": 1.0, "ap50": 1.0, "tp": 0.0, "fp": 0.0, "fn": 0.0}
    if not ground_truths:
        return {
            "precision": 0.0,
            "recall": 1.0,
            "ap50": 0.0,
            "tp": 0.0,
            "fp": float(len(predictions)),
            "fn": 0.0,
        }
    if not predictions:
        return {
            "precision": 0.0,
            "recall": 0.0,
            "ap50": 0.0,
            "tp": 0.0,
            "fp": 0.0,
            "fn": float(len(ground_truths)),
        }

    # Prefix each GT tuple with frame index if caller passed unindexed items
    sorted_preds = sorted(predictions, key=lambda x: x[1], reverse=True)
    matched_gt: set[int] = set()
    tps = np.zeros(len(sorted_preds), dtype=np.float64)
    fps = np.zeros(len(sorted_preds), dtype=np.float64)

    for i, (pred_img_idx, _conf, pbox) in enumerate(sorted_preds):
        best_iou = 0.0
        best_gt_idx = -1
        for g_idx, (gt_img_idx, gbox) in enumerate(ground_truths):
            if g_idx in matched_gt:
                continue
            if class_agnostic and pred_img_idx != gt_img_idx:
                continue
            iou = compute_iou(pbox, gbox)
            if iou >= iou_threshold and iou > best_iou:
                best_iou = iou
                best_gt_idx = g_idx
        if best_gt_idx >= 0:
            matched_gt.add(best_gt_idx)
            tps[i] = 1.0
        else:
            fps[i] = 1.0

    cum_tp = np.cumsum(tps)
    cum_fp = np.cumsum(fps)
    recalls = cum_tp / len(ground_truths)
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # 101-point VOC/COCO-style AP interpolation
    ap = 0.0
    for r_thresh in np.linspace(0.0, 1.0, 101):
        p_above = precisions[recalls >= r_thresh]
        ap += float(np.max(p_above)) if p_above.size > 0 else 0.0
    ap /= 101.0

    tp_tot = float(np.sum(tps))
    fp_tot = float(np.sum(fps))
    fn_tot = float(len(ground_truths) - tp_tot)
    return {
        "precision": tp_tot / max(1.0, tp_tot + fp_tot),
        "recall": tp_tot / len(ground_truths),
        "ap50": ap,
        "tp": tp_tot,
        "fp": fp_tot,
        "fn": fn_tot,
    }


def evaluate_yolo_dataset(
    detector: YOLODetector,
    images_dir: Path,
    labels_dir: Path | None = None,
    crop_dir: Path = Path("data/eval_c1_crops"),
    iou_threshold: float = 0.50,
) -> dict[str, Any]:
    """Evaluate Child 1 detector on a labeled folder (YOLO .txt) or manifest."""
    exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
    images = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
    if not images:
        raise ValueError(f"No images found in {images_dir}")

    preds: list[tuple[int, float, list[float]]] = []
    gts: list[tuple[int, list[float]]] = []
    latencies_ms: list[float] = []
    full_frame_count = 0
    detected_frames = 0

    for img_idx, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]

        lbl_dir = labels_dir or img_path.parent
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        for _cls_id, gbox in load_yolo_txt_boxes(lbl_path, w, h):
            gts.append((img_idx, gbox))

        t0 = time.perf_counter()
        dets = detector.infer(str(img_path), crop_dir, f"c1eval_{img_idx}")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        if dets:
            detected_frames += 1
        for d in dets:
            if d.label == "full_frame":
                full_frame_count += 1
            else:
                preds.append((img_idx, d.confidence, d.bbox))

    arr = np.array(latencies_ms, dtype=np.float64)
    metrics: dict[str, Any] = {
        "total_images": len(images),
        "frames_with_output": detected_frames,
        "full_frame_fallbacks": full_frame_count,
        "yolo_box_count": len(preds),
        "gt_box_count": len(gts),
        "mean_ms": float(np.mean(arr)),
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
    }
    if gts:
        box_metrics = compute_detection_metrics(preds, gts, iou_threshold=iou_threshold)
        metrics["map50_box_only"] = box_metrics["ap50"]
        metrics["recall_box_only"] = box_metrics["recall"]
        metrics["precision_box_only"] = box_metrics["precision"]
        metrics.update(box_metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Child 1 (YOLODetector) recall, mAP@0.50, and latency.")
    parser.add_argument("--images-dir", type=Path, default=Path("data/real/golden"))
    parser.add_argument("--labels-dir", type=Path, default=None)
    parser.add_argument("--weights", type=str, default="yolo11n.pt")
    parser.add_argument("--rules", type=Path, default=Path("orchestrator/rules.yaml"))
    parser.add_argument("--no-fallback", action="store_true", help="Disable full-frame fallback during eval.")
    args = parser.parse_args()

    rules = SwarmRules.load(args.rules)
    detector = YOLODetector(
        weights=args.weights,
        conf_threshold=rules.c1_ignore_below,
        fallback_full_frame=not args.no_fallback,
    )
    res = evaluate_yolo_dataset(
        detector=detector,
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
