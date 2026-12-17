from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from contracts.schemas import Detection

DEFAULT_IGNORE_LABELS = frozenset(
    {
        "person",
        "clock",
        "chair",
        "couch",
        "bed",
        "dining table",
        "tv",
        "potted plant",
        "refrigerator",
    }
)


class YOLODetector:
    """Real Child 1 detector using Ultralytics YOLO on CPU with full-frame fallback."""

    def __init__(
        self,
        weights: str = "yolo11n.pt",
        model_version: str = "child1-yolo11n-v1",
        conf_threshold: float = 0.50,
        fallback_full_frame: bool = True,
        device: str = "cpu",
        ignore_labels: frozenset[str] | set[str] | None = None,
    ) -> None:
        self.weights = weights
        self.model_version = model_version
        self.conf_threshold = conf_threshold
        self.fallback_full_frame = fallback_full_frame
        self.device = device
        self.ignore_labels = (
            frozenset(ignore_labels) if ignore_labels is not None else DEFAULT_IGNORE_LABELS
        )
        self.model = YOLO(weights)

    def infer(self, frame_path: str, crop_dir: Path, trace_id: str) -> list[Detection]:
        img = cv2.imread(frame_path)
        if img is None:
            return []
        h, w = img.shape[:2]
        crop_dir.mkdir(parents=True, exist_ok=True)

        results = self.model.predict(
            source=img,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False,
        )
        detections: list[Detection] = []
        idx = 0
        for res in results:
            if res.boxes is None:
                continue
            names = res.names or {}
            for box in res.boxes:
                xyxy = box.xyxy[0].tolist()
                conf = float(box.conf[0].item())
                cls_id = int(box.cls[0].item())
                label = str(names.get(cls_id, cls_id))
                if label in self.ignore_labels:
                    continue

                x1 = max(0, int(xyxy[0]))
                y1 = max(0, int(xyxy[1]))
                x2 = min(w, int(xyxy[2]))
                y2 = min(h, int(xyxy[3]))
                if x2 <= x1 or y2 <= y1:
                    continue

                crop = img[y1:y2, x1:x2]
                crop_path = crop_dir / f"{trace_id}_{idx}.jpg"
                cv2.imwrite(str(crop_path), crop)
                detections.append(
                    Detection(
                        bbox=[float(x1), float(y1), float(x2), float(y2)],
                        label=label,
                        confidence=conf,
                        crop_ref=str(crop_path),
                    )
                )
                idx += 1

        if not detections and self.fallback_full_frame:
            crop_path = crop_dir / f"{trace_id}_full.jpg"
            cv2.imwrite(str(crop_path), img)
            detections.append(
                Detection(
                    bbox=[0.0, 0.0, float(w), float(h)],
                    label="full_frame",
                    confidence=0.80,
                    crop_ref=str(crop_path),
                )
            )
        return detections

    def benchmark_frame(
        self, frame_path: str | Path, crop_dir: Path, runs: int = 50, warmup: int = 5
    ) -> dict[str, float]:
        times_ms: list[float] = []
        for i in range(warmup + runs):
            t0 = time.perf_counter()
            self.infer(str(frame_path), crop_dir, f"bench_{i}")
            dt = (time.perf_counter() - t0) * 1000.0
            if i >= warmup:
                times_ms.append(dt)
        arr = np.array(times_ms, dtype=np.float64)
        return {
            "runs": float(runs),
            "mean_ms": float(np.mean(arr)),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
        }
