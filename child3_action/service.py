from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Protocol

from pydantic import ValidationError

from common.bus import MessageBus
from common.topics import TOPIC_C3_REQUEST, TOPIC_C3_RESULT, TOPIC_ERRORS, TOPIC_HEALTH
from contracts.schemas import (
    C3DecisionPayload,
    C3RequestPayload,
    Envelope,
    HealthPayload,
    ToolCall,
)


class ReasonerBackend(Protocol):
    model_version: str

    def infer(self, request: C3RequestPayload) -> C3DecisionPayload: ...


class MockReasoner:
    """Deterministic mock reasoner for pipeline and rules testing."""

    def __init__(
        self,
        model_version: str = "mock-c3-v1",
        infer_fn: Callable[[C3RequestPayload], C3DecisionPayload] | None = None,
    ) -> None:
        self.model_version = model_version
        self.infer_fn = infer_fn

    def infer(self, request: C3RequestPayload) -> C3DecisionPayload:
        if self.infer_fn is not None:
            return self.infer_fn(request)

        if not request.db_available or not request.items:
            return C3DecisionPayload(
                action="escalate",
                tool_calls=[ToolCall(tool="escalate", args={"reason": "missing context or db"})],
                reason="missing context or db unavailable",
                confidence=1.0,
            )

        item = request.items[0]
        if item.catalog_id == "unknown" or item.item_record is None:
            return C3DecisionPayload(
                action="escalate",
                tool_calls=[ToolCall(tool="escalate", args={"reason": f"unknown or missing item {item.catalog_id}"})],
                reason="item not in catalog",
                confidence=0.95,
            )

        expected = item.item_record.get("expected_action", "log")
        if expected == "alert":
            return C3DecisionPayload(
                action="alert",
                tool_calls=[
                    ToolCall(
                        tool="raise_alert",
                        args={"level": "high", "message": f"Restricted item detected: {item.catalog_id}"},
                    )
                ],
                reason="catalog rule requires alert",
                confidence=0.95,
            )

        event_type = "received" if item.open_orders else "observed"
        return C3DecisionPayload(
            action="log",
            tool_calls=[
                ToolCall(
                    tool="log_event",
                    args={
                        "catalog_id": item.catalog_id,
                        "event_type": event_type,
                        "note": f"matched similarity={item.similarity:.3f}",
                    },
                )
            ],
            reason=f"known item {item.catalog_id} ({event_type})",
            confidence=0.95,
        )


class Child3Service:
    def __init__(self, bus: MessageBus, backend: ReasonerBackend | None = None) -> None:
        self.bus = bus
        self.backend = backend or MockReasoner()
        self.bus.subscribe(TOPIC_C3_REQUEST, self._on_message)

    def publish_health(self, status: str = "ok") -> None:
        payload = HealthPayload(
            service="child3_action",
            status=status,  # type: ignore[arg-type]
            model_version=self.backend.model_version,
        )
        env = Envelope(
            producer="child3_action",
            model_version=self.backend.model_version,
            payload=payload.model_dump(),
        )
        self.bus.publish(TOPIC_HEALTH, env.model_dump())

    def _on_message(self, topic: str, raw: bytes) -> None:
        try:
            env = Envelope.model_validate_json(raw)
            req = C3RequestPayload.model_validate(env.payload)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            self.bus.publish(
                TOPIC_ERRORS,
                {"service": "child3_action", "error": f"invalid request: {exc}"},
            )
            return

        t0 = time.perf_counter()
        decision = self.backend.infer(req)
        decision.latency_ms = (time.perf_counter() - t0) * 1000.0
        out_env = Envelope(
            trace_id=env.trace_id,
            request_id=env.request_id,
            frame_ts=env.frame_ts,
            producer="child3_action",
            model_version=self.backend.model_version,
            payload=decision.model_dump(),
        )
        self.bus.publish(TOPIC_C3_RESULT, out_env.model_dump())
