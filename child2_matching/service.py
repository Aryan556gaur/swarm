from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Protocol

from pydantic import ValidationError

from common.bus import MessageBus
from common.topics import TOPIC_C2_REQUEST, TOPIC_C2_RESULT, TOPIC_ERRORS, TOPIC_HEALTH
from contracts.schemas import (
    C2RequestItem,
    C2RequestPayload,
    C2ResultPayload,
    Envelope,
    HealthPayload,
    MatchItem,
)


class MatcherBackend(Protocol):
    model_version: str

    def infer(self, crops: list[C2RequestItem]) -> list[MatchItem]: ...


class MockMatcher:
    """Deterministic mock matcher for pipeline and rules testing."""

    def __init__(
        self,
        model_version: str = "mock-c2-v1",
        default_catalog_id: str = "part-4471-b",
        default_similarity: float = 0.91,
        infer_fn: Callable[[list[C2RequestItem]], list[MatchItem]] | None = None,
    ) -> None:
        self.model_version = model_version
        self.default_catalog_id = default_catalog_id
        self.default_similarity = default_similarity
        self.infer_fn = infer_fn

    def infer(self, crops: list[C2RequestItem]) -> list[MatchItem]:
        if self.infer_fn is not None:
            return self.infer_fn(crops)
        return [
            MatchItem(
                bbox=c.bbox,
                catalog_id=self.default_catalog_id,
                similarity=self.default_similarity,
                crop_ref=c.crop_ref,
            )
            for c in crops
        ]


class Child2Service:
    def __init__(self, bus: MessageBus, backend: MatcherBackend | None = None) -> None:
        self.bus = bus
        self.backend = backend or MockMatcher()
        self.bus.subscribe(TOPIC_C2_REQUEST, self._on_message)

    def publish_health(self, status: str = "ok") -> None:
        payload = HealthPayload(
            service="child2_matching",
            status=status,  # type: ignore[arg-type]
            model_version=self.backend.model_version,
        )
        env = Envelope(
            producer="child2_matching",
            model_version=self.backend.model_version,
            payload=payload.model_dump(),
        )
        self.bus.publish(TOPIC_HEALTH, env.model_dump())

    def _on_message(self, topic: str, raw: bytes) -> None:
        try:
            env = Envelope.model_validate_json(raw)
            req = C2RequestPayload.model_validate(env.payload)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            self.bus.publish(
                TOPIC_ERRORS,
                {"service": "child2_matching", "error": f"invalid request: {exc}"},
            )
            return

        t0 = time.perf_counter()
        matches = self.backend.infer(req.crops)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        res_payload = C2ResultPayload(matches=matches, latency_ms=latency_ms)
        out_env = Envelope(
            trace_id=env.trace_id,
            request_id=env.request_id,
            frame_ts=env.frame_ts,
            producer="child2_matching",
            model_version=self.backend.model_version,
            payload=res_payload.model_dump(),
        )
        self.bus.publish(TOPIC_C2_RESULT, out_env.model_dump())
