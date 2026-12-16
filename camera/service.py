from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from common.bus import MessageBus
from common.topics import TOPIC_FRAMES
from contracts.schemas import Envelope, FramePayload


def compute_motion_score(prev_gray: np.ndarray | None, curr_bgr: np.ndarray) -> tuple[float, np.ndarray]:
    gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 0)
    if prev_gray is None or prev_gray.shape != gray.shape:
        return 1.0, gray
    diff = cv2.absdiff(prev_gray, gray)
    _, thresh = cv2.threshold(diff, 20, 255, cv2.THRESH_BINARY)
    score = float(np.mean(thresh > 0))
    return score, gray


class CameraService:
    def __init__(
        self,
        bus: MessageBus,
        camera_id: str = "cam0",
        model_version: str = "camera-v1",
    ) -> None:
        self.bus = bus
        self.camera_id = camera_id
        self.model_version = model_version
        self._prev_gray: np.ndarray | None = None

    def publish_frame_file(self, frame_path: str | Path, motion_score: float | None = None) -> str:
        p = Path(frame_path)
        img = cv2.imread(str(p))
        if img is None:
            raise FileNotFoundError(f"cannot read frame: {p}")
        h, w = img.shape[:2]
        if motion_score is None:
            motion_score, self._prev_gray = compute_motion_score(self._prev_gray, img)

        payload = FramePayload(
            frame_path=str(p),
            camera_id=self.camera_id,
            motion_score=motion_score,
            width=w,
            height=h,
        )
        env = Envelope(
            producer="camera",
            model_version=self.model_version,
            payload=payload.model_dump(),
        )
        self.bus.publish(TOPIC_FRAMES, env.model_dump())
        return env.trace_id
