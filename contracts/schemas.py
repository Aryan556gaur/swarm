from __future__ import annotations

from datetime import UTC, datetime
from typing import Any, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Envelope(StrictModel):
    trace_id: str = Field(default_factory=lambda: str(uuid4()))
    request_id: str = Field(default_factory=lambda: str(uuid4()))
    frame_ts: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat().replace("+00:00", "Z")
    )
    producer: str
    model_version: str
    schema_version: str = "1.0"
    payload: dict[str, Any]


class FramePayload(StrictModel):
    frame_path: str
    camera_id: str = "cam0"
    motion_score: float = Field(ge=0.0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)


class C1RequestPayload(StrictModel):
    frame_path: str


class Detection(StrictModel):
    bbox: list[float] = Field(min_length=4, max_length=4)
    label: str = Field(alias="class")
    confidence: float = Field(ge=0.0, le=1.0)
    crop_ref: str


class C1ResultPayload(StrictModel):
    detections: list[Detection] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)


class C2RequestItem(StrictModel):
    bbox: list[float] = Field(min_length=4, max_length=4)
    crop_ref: str
    label: str = Field(default="object", alias="class")
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class C2RequestPayload(StrictModel):
    crops: list[C2RequestItem]


class MatchItem(StrictModel):
    bbox: list[float] = Field(min_length=4, max_length=4)
    catalog_id: str
    similarity: float = Field(ge=-1.0, le=1.0)
    crop_ref: str | None = None


class C2ResultPayload(StrictModel):
    matches: list[MatchItem] = Field(default_factory=list)
    latency_ms: float = Field(default=0.0, ge=0.0)


class ToolCall(StrictModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class C3ContextItem(StrictModel):
    catalog_id: str
    similarity: float
    bbox: list[float] = Field(min_length=4, max_length=4)
    item_record: dict[str, Any] | None = None
    open_orders: list[dict[str, Any]] = Field(default_factory=list)


class C3RequestPayload(StrictModel):
    items: list[C3ContextItem]
    db_available: bool = True


class C3DecisionPayload(StrictModel):
    action: Literal["log", "alert", "escalate", "ignore"]
    tool_calls: list[ToolCall] = Field(default_factory=list)
    reason: str
    confidence: float = Field(ge=0.0, le=1.0)
    latency_ms: float = Field(default=0.0, ge=0.0)


class HealthPayload(StrictModel):
    service: str
    status: Literal["ok", "degraded", "starting"] = "ok"
    model_version: str


class EscalationPayload(StrictModel):
    reason: str
    stage: str
    trace: dict[str, Any] = Field(default_factory=dict)
