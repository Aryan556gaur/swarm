from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

import cv2
from pydantic import ValidationError

from common.bus import MessageBus
from common.topics import TOPIC_C1_REQUEST, TOPIC_C1_RESULT, TOPIC_ERRORS, TOPIC_HEALTH
from contracts.schemas import (
    C1RequestPayload,
    C1ResultPayload,
    Detection,
    Envelope,
    HealthPayload,
)


class DetectorBackend(Protocol):
    model_version: str

    def infer(self, frame_path: str, crop_dir: Path, trace_id: str) -> list[Detection]: ...


class MockDetector:
    """Deterministic mock detector for pipeline and rules testing."""

    def __init__(
        self,
        model_version: str = "mock-c1-v1",
        fixed_detections: list[dict] | None = None,
        infer_fn: Callable[[str, Path, str], list[Detection]] | None = None,
    ) -> None:
        self.model_version = model_version
        self.fixed_detections = fixed_detections
        self.infer_fn = infer_fn

    def infer(self, frame_path: str, crop_dir: Path, trace_id: str) -> list[Detection]:
        if self.infer_fn is not None:
            return self.infer_fn(frame_path, crop_dir, trace_id)
        crop_dir.mkdir(parents=True, exist_ok=True)
        crop_path = crop_dir / f"{trace_id}_0.jpg"
        img = cv2.imread(frame_path) if Path(frame_path).exists() else None
        if img is not None:
            h, w = img.shape[:2]
            x1, y1, x2, y2 = int(w * 0.2), int(h * 0.2), int(w * 0.8), int(h * 0.8)
            crop = img[y1:y2, x1:x2]
            cv2.imwrite(str(crop_path), crop if crop.size > 0 else img)
            bbox = [float(x1), float(y1), float(x2), float(y2)]
        else:
            bbox = [100.0, 100.0, 300.0, 300.0]

        if self.fixed_detections is not None:
            out: list[Detection] = []
            for idx, d in enumerate(self.fixed_detections):
                cpath = crop_dir / f"{trace_id}_{idx}.jpg"
                out.append(
                    Detection(
                        bbox=d.get("bbox", bbox),
                        label=d.get("class", d.get("label", "item")),
                        confidence=d.get("confidence", 0.92),
                        crop_ref=d.get("crop_ref", str(cpath)),
                    )
                )
            return out

        return [
            Detection(
                bbox=bbox,
                label="item",
                confidence=0.92,
                crop_ref=str(crop_path),
            )
        ]


class Child1Service:
    def __init__(
        self,
        bus: MessageBus,
        backend: DetectorBackend | None = None,
        crop_dir: str | Path = "data/crops",
    ) -> None:
        self.bus = bus
        self.backend = backend or MockDetector()
        self.crop_dir = Path(crop_dir)
        self.crop_dir.mkdir(parents=True, exist_ok=True)
        self.bus.subscribe(TOPIC_C1_REQUEST, self._on_message)

    def publish_health(self, status: str = "ok") -> None:
        payload = HealthPayload(
            service="child1_perception",
            status=status,  # type: ignore[arg-type]
            model_version=self.backend.model_version,
        )
        env = Envelope(
            producer="child1_perception",
            model_version=self.backend.model_version,
            payload=payload.model_dump(),
        )
        self.bus.publish(TOPIC_HEALTH, env.model_dump())

    def _on_message(self, topic: str, raw: bytes) -> None:
        try:
            env = Envelope.model_validate_json(raw)
            req = C1RequestPayload.model_validate(env.payload)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            self.bus.publish(
                TOPIC_ERRORS,
                {"service": "child1_perception", "error": f"invalid request: {exc}"},
            )
            return

        t0 = time.perf_counter()
        detections = self.backend.infer(req.frame_path, self.crop_dir, env.trace_id)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        res_payload = C1ResultPayload(detections=detections, latency_ms=latency_ms)
        out_env = Envelope(
            trace_id=env.trace_id,
            request_id=env.request_id,
            frame_ts=env.frame_ts,
            producer="child1_perception",
            model_version=self.backend.model_version,
            payload=res_payload.model_dump(by_alias=True),
        )
        self.bus.publish(TOPIC_C1_RESULT, out_env.model_dump())
