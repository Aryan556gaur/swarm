from __future__ import annotations

import time
from dataclasses import dataclass, field


def compute_iou(a: list[float], b: list[float]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


@dataclass
class TrackState:
    track_id: str
    bbox: list[float]
    label: str
    frames_seen: int = 1
    mid_band_streak: int = 0
    processed: bool = False
    last_seen: float = field(default_factory=time.monotonic)


class IoUTracker:
    """Tracks detections across frames by IoU so each item is processed once."""

    def __init__(self, iou_threshold: float = 0.5, ttl_seconds: float = 30.0) -> None:
        self.iou_threshold = iou_threshold
        self.ttl_seconds = ttl_seconds
        self._tracks: dict[str, TrackState] = {}
        self._seq = 0

    def prune(self, now: float | None = None) -> None:
        t = time.monotonic() if now is None else now
        expired = [tid for tid, st in self._tracks.items() if (t - st.last_seen) > self.ttl_seconds]
        for tid in expired:
            del self._tracks[tid]

    def update(
        self,
        bbox: list[float],
        label: str,
        is_mid_band: bool,
        now: float | None = None,
    ) -> TrackState:
        t = time.monotonic() if now is None else now
        self.prune(t)
        best_id: str | None = None
        best_iou = 0.0
        for tid, st in self._tracks.items():
            iou = compute_iou(st.bbox, bbox)
            if iou >= self.iou_threshold and iou > best_iou:
                best_iou = iou
                best_id = tid

        if best_id is not None:
            st = self._tracks[best_id]
            st.bbox = list(bbox)
            st.label = label
            st.frames_seen += 1
            st.mid_band_streak = (st.mid_band_streak + 1) if is_mid_band else 0
            st.last_seen = t
            return st

        self._seq += 1
        tid = f"trk-{self._seq:05d}"
        st = TrackState(
            track_id=tid,
            bbox=list(bbox),
            label=label,
            frames_seen=1,
            mid_band_streak=1 if is_mid_band else 0,
            processed=False,
            last_seen=t,
        )
        self._tracks[tid] = st
        return st

    def mark_processed(self, track_id: str) -> None:
        if track_id in self._tracks:
            self._tracks[track_id].processed = True
