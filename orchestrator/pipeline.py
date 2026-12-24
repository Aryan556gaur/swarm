from __future__ import annotations

import hashlib
import json
import queue
import threading
import time
from typing import Any

from pydantic import ValidationError

from child3_action.tools import execute_tool
from common.bus import MessageBus
from common.topics import (
    TOPIC_C1_REQUEST,
    TOPIC_C1_RESULT,
    TOPIC_C2_REQUEST,
    TOPIC_C2_RESULT,
    TOPIC_C3_REQUEST,
    TOPIC_C3_RESULT,
    TOPIC_ERRORS,
    TOPIC_ESCALATIONS,
    TOPIC_FRAMES,
    TOPIC_HEALTH,
)
from contracts.schemas import (
    C1RequestPayload,
    C1ResultPayload,
    C2RequestItem,
    C2RequestPayload,
    C2ResultPayload,
    C3ContextItem,
    C3DecisionPayload,
    C3RequestPayload,
    Detection,
    Envelope,
    EscalationPayload,
    FramePayload,
    HealthPayload,
    MatchItem,
)
from database.store import DatabaseUnavailableError, SwarmDatabase
from orchestrator.rules import SwarmRules, validate_c3_decision
from orchestrator.tracker import IoUTracker


def make_idempotency_key(track_id: str, tool: str, args: dict[str, Any]) -> str:
    raw = json.dumps({"track_id": track_id, "tool": tool, "args": args}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class Orchestrator:
    """Deterministic hub-and-spoke orchestrator owning all routing, rules, and tool execution."""

    def __init__(
        self,
        bus: MessageBus,
        db: SwarmDatabase,
        rules: SwarmRules | None = None,
        clock: Any = None,
    ) -> None:
        self.bus = bus
        self.db = db
        self.rules = rules or SwarmRules()
        self.clock = clock or time.monotonic
        self.tracker = IoUTracker(
            iou_threshold=self.rules.iou_match_threshold,
            ttl_seconds=self.rules.track_ttl_seconds,
        )

        self._frame_q: queue.Queue[Envelope | None] = queue.Queue()
        self._pending_lock = threading.Lock()
        self._pending: dict[str, tuple[threading.Event, Envelope | None]] = {}

        now = self.clock()
        self._last_seen: dict[str, float] = {
            "child1_perception": now,
            "child2_matching": now,
            "child3_action": now,
        }
        self.degraded = False
        self.degraded_children: set[str] = set()
        self.escalations: list[dict[str, Any]] = []
        self.errors: list[dict[str, Any]] = []

        self._running = False
        self._worker: threading.Thread | None = None

        self.bus.subscribe(TOPIC_FRAMES, self._on_frame_msg)
        self.bus.subscribe(TOPIC_C1_RESULT, self._on_child_result)
        self.bus.subscribe(TOPIC_C2_RESULT, self._on_child_result)
        self.bus.subscribe(TOPIC_C3_RESULT, self._on_child_result)
        self.bus.subscribe(TOPIC_HEALTH, self._on_health)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._worker = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker.start()

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self._frame_q.put(None)
        if self._worker is not None:
            self._worker.join(timeout=2.0)

    def _drop_malformed(self, topic: str, err: str) -> None:
        info = {"topic": topic, "error": err}
        self.errors.append(info)
        self.bus.publish(TOPIC_ERRORS, info)

    def _on_frame_msg(self, topic: str, raw: bytes) -> None:
        if len(raw) > self.rules.max_message_bytes:
            self._drop_malformed(topic, f"oversized message: {len(raw)} bytes")
            return
        try:
            env = Envelope.model_validate_json(raw)
            FramePayload.model_validate(env.payload)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            self._drop_malformed(topic, f"malformed frame message: {exc}")
            return
        self._frame_q.put(env)

    def _on_health(self, topic: str, raw: bytes) -> None:
        if len(raw) > self.rules.max_message_bytes:
            self._drop_malformed(topic, f"oversized health message: {len(raw)} bytes")
            return
        try:
            env = Envelope.model_validate_json(raw)
            hp = HealthPayload.model_validate(env.payload)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            self._drop_malformed(topic, f"malformed health message: {exc}")
            return
        self._mark_child_alive(hp.service)

    def _on_child_result(self, topic: str, raw: bytes) -> None:
        if len(raw) > self.rules.max_message_bytes:
            self._drop_malformed(topic, f"oversized child message: {len(raw)} bytes")
            return
        try:
            env = Envelope.model_validate_json(raw)
        except (ValidationError, ValueError, json.JSONDecodeError) as exc:
            self._drop_malformed(topic, f"malformed child envelope: {exc}")
            return

        self._mark_child_alive(env.producer)
        with self._pending_lock:
            entry = self._pending.get(env.request_id)
        if entry is not None:
            ev, _ = entry
            with self._pending_lock:
                self._pending[env.request_id] = (ev, env)
            ev.set()

    def _mark_child_alive(self, service: str) -> None:
        if service not in self._last_seen:
            return
        self._last_seen[service] = self.clock()
        if service in self.degraded_children:
            self.degraded_children.discard(service)
            if not self.degraded_children:
                self.degraded = False

    def _mark_child_degraded(self, service: str, trace_id: str | None = None) -> None:
        self.degraded_children.add(service)
        self.degraded = True
        if trace_id is not None:
            self._emit_escalation(
                trace_id=trace_id,
                stage=service,
                reason=f"{service} silent > {self.rules.child_timeout_seconds}s (degraded)",
                trace={"degraded_children": sorted(self.degraded_children)},
            )

    def check_health(self) -> bool:
        """Check whether any child has been silent longer than child_timeout_seconds."""
        now = self.clock()
        for service, ts in self._last_seen.items():
            if (now - ts) > self.rules.child_timeout_seconds and service not in self.degraded_children:
                self._mark_child_degraded(service)
        return not self.degraded

    def _rpc(
        self,
        topic: str,
        req_env: Envelope,
        child_name: str,
        timeout_override: float | None = None,
    ) -> Envelope | None:
        ev = threading.Event()
        with self._pending_lock:
            self._pending[req_env.request_id] = (ev, None)
        try:
            self.bus.publish(topic, req_env.model_dump())
            timeout = timeout_override if timeout_override is not None else self.rules.child_timeout_seconds
            ok = ev.wait(timeout=timeout)
            if not ok:
                self._mark_child_degraded(child_name, trace_id=req_env.trace_id)
                return None
            with self._pending_lock:
                _, resp = self._pending[req_env.request_id]
            return resp
        finally:
            with self._pending_lock:
                self._pending.pop(req_env.request_id, None)

    def _emit_escalation(
        self,
        trace_id: str,
        stage: str,
        reason: str,
        trace: dict[str, Any] | None = None,
    ) -> None:
        payload = EscalationPayload(reason=reason, stage=stage, trace=trace or {})
        env = Envelope(
            trace_id=trace_id,
            producer="orchestrator",
            model_version="orchestrator-v1",
            payload=payload.model_dump(),
        )
        self.escalations.append({"trace_id": trace_id, "stage": stage, "reason": reason})
        self.bus.publish(TOPIC_ESCALATIONS, env.model_dump())

    def _worker_loop(self) -> None:
        while self._running:
            env = self._frame_q.get()
            if env is None:
                break
            self.process_frame_envelope(env)

    def process_frame_envelope(self, frame_env: Envelope) -> dict[str, Any]:
        """Process one validated frame envelope synchronously and return trace summary."""
        t_start = time.perf_counter()
        frame = FramePayload.model_validate(frame_env.payload)
        trace_id = frame_env.trace_id
        latencies: dict[str, float] = {}
        model_versions: dict[str, str] = {"camera": frame_env.model_version}

        def finish(status: str, action: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
            latencies["total_ms"] = (time.perf_counter() - t_start) * 1000.0
            summary = {
                "trace_id": trace_id,
                "status": status,
                "action": action,
                "latencies": latencies,
                "model_versions": model_versions,
                "details": extra or {},
            }
            self.db.save_trace(
                trace_id=trace_id,
                frame_ts=frame_env.frame_ts,
                status=status,
                action=action,
                latencies=latencies,
                model_versions=model_versions,
                payload=summary,
            )
            return summary

        self.check_health()

        # 1. Motion check
        if frame.motion_score < self.rules.motion_min_score:
            return finish("skipped", "ignore", {"reason": "no motion"})

        # 2. Child 1 perception
        c1_req = Envelope(
            trace_id=trace_id,
            frame_ts=frame_env.frame_ts,
            producer="orchestrator",
            model_version="orchestrator-v1",
            payload=C1RequestPayload(frame_path=frame.frame_path).model_dump(),
        )
        t_c1 = time.perf_counter()
        c1_env = self._rpc(TOPIC_C1_REQUEST, c1_req, "child1_perception")
        latencies["c1_ms"] = (time.perf_counter() - t_c1) * 1000.0
        if c1_env is None:
            return finish("degraded", "escalate", {"reason": "child1 timeout"})

        try:
            c1_res = C1ResultPayload.model_validate(c1_env.payload)
        except ValidationError as exc:
            self._drop_malformed(TOPIC_C1_RESULT, f"malformed c1 result: {exc}")
            return finish("error", "escalate", {"reason": "malformed c1 result"})
        model_versions["c1"] = c1_env.model_version

        # 3. Confidence filtering + 3-frame persistence + IoU deduplication
        ready_items: list[tuple[str, Detection]] = []
        for det in c1_res.detections:
            if det.confidence < self.rules.c1_ignore_below:
                continue
            is_mid = self.rules.c1_persist_min <= det.confidence < self.rules.c1_persist_max
            track = self.tracker.update(det.bbox, det.label, is_mid_band=is_mid)
            if track.processed:
                continue
            if is_mid and track.mid_band_streak < self.rules.c1_persist_frames:
                continue
            ready_items.append((track.track_id, det))

        if not ready_items:
            return finish("filtered", "ignore", {"reason": "no new persistent detections"})

        # 4. Child 2 matching
        c2_items = [
            C2RequestItem(
                bbox=det.bbox,
                crop_ref=det.crop_ref,
                label=det.label,
                confidence=det.confidence,
            )
            for _, det in ready_items
        ]
        c2_req = Envelope(
            trace_id=trace_id,
            frame_ts=frame_env.frame_ts,
            producer="orchestrator",
            model_version="orchestrator-v1",
            payload=C2RequestPayload(crops=c2_items).model_dump(by_alias=True),
        )
        t_c2 = time.perf_counter()
        c2_env = self._rpc(TOPIC_C2_REQUEST, c2_req, "child2_matching")
        latencies["c2_ms"] = (time.perf_counter() - t_c2) * 1000.0
        if c2_env is None:
            return finish("degraded", "escalate", {"reason": "child2 timeout"})

        try:
            c2_res = C2ResultPayload.model_validate(c2_env.payload)
        except ValidationError as exc:
            self._drop_malformed(TOPIC_C2_RESULT, f"malformed c2 result: {exc}")
            return finish("error", "escalate", {"reason": "malformed c2 result"})
        model_versions["c2"] = c2_env.model_version

        # Thresholding -> orchestrator owns "unknown"
        normalized_matches: list[MatchItem] = []
        for m in c2_res.matches:
            cid = m.catalog_id if m.similarity >= self.rules.c2_similarity_threshold else "unknown"
            normalized_matches.append(
                MatchItem(
                    bbox=m.bbox,
                    catalog_id=cid,
                    similarity=m.similarity,
                    crop_ref=m.crop_ref,
                )
            )

        if not normalized_matches or all(m.catalog_id == "unknown" for m in normalized_matches):
            for tid, _ in ready_items:
                self.tracker.mark_processed(tid)
            self._emit_escalation(
                trace_id=trace_id,
                stage="child2_matching",
                reason="all matches unknown",
                trace={"matches": [m.model_dump() for m in normalized_matches]},
            )
            return finish("escalated", "escalate", {"reason": "all matches unknown"})

        # 5. Safe DB lookup (hard rule: DB down or missing record -> escalate only; never pass free-text notes)
        try:
            if not self.db.is_available():
                raise DatabaseUnavailableError("db unavailable")
            ctx_items: list[C3ContextItem] = []
            for m in normalized_matches:
                if m.catalog_id == "unknown":
                    continue
                rec = self.db.get_item_safe(m.catalog_id)
                if rec is None:
                    for tid, _ in ready_items:
                        self.tracker.mark_processed(tid)
                    self._emit_escalation(
                        trace_id=trace_id,
                        stage="database",
                        reason=f"catalog record missing for {m.catalog_id}",
                    )
                    return finish("escalated", "escalate", {"reason": "missing catalog record"})
                orders = self.db.get_open_orders(m.catalog_id)
                ctx_items.append(
                    C3ContextItem(
                        catalog_id=m.catalog_id,
                        similarity=m.similarity,
                        bbox=m.bbox,
                        item_record=rec,
                        open_orders=orders,
                    )
                )
        except DatabaseUnavailableError as exc:
            self._emit_escalation(
                trace_id=trace_id,
                stage="database",
                reason=f"database unavailable: {exc}",
            )
            return finish("escalated", "escalate", {"reason": "database unavailable"})

        # 6. Child 3 reasoning with validation + 1 retry -> escalate
        decision: C3DecisionPayload | None = None
        c3_model_ver = "unknown"
        t_c3 = time.perf_counter()
        last_err = "no response"
        for _attempt in range(self.rules.c3_max_retries + 1):
            c3_req = Envelope(
                trace_id=trace_id,
                frame_ts=frame_env.frame_ts,
                producer="orchestrator",
                model_version="orchestrator-v1",
                payload=C3RequestPayload(items=ctx_items, db_available=True).model_dump(),
            )
            c3_env = self._rpc(
                TOPIC_C3_REQUEST,
                c3_req,
                "child3_action",
                timeout_override=self.rules.c3_timeout_seconds,
            )
            if c3_env is None:
                latencies["c3_ms"] = (time.perf_counter() - t_c3) * 1000.0
                return finish("degraded", "escalate", {"reason": "child3 timeout"})
            c3_model_ver = c3_env.model_version
            try:
                cand = C3DecisionPayload.model_validate(c3_env.payload)
            except ValidationError as exc:
                last_err = f"schema error: {exc}"
                continue
            valid, reason = validate_c3_decision(cand, self.rules)
            if valid:
                decision = cand
                break
            last_err = reason

        latencies["c3_ms"] = (time.perf_counter() - t_c3) * 1000.0
        model_versions["c3"] = c3_model_ver

        if decision is None:
            self._emit_escalation(
                trace_id=trace_id,
                stage="child3_action",
                reason=f"invalid c3 output after retry: {last_err}",
            )
            return finish("escalated", "escalate", {"reason": f"invalid c3 output: {last_err}"})

        if decision.action == "escalate":
            for tid, _ in ready_items:
                self.tracker.mark_processed(tid)
            self._emit_escalation(
                trace_id=trace_id,
                stage="child3_action",
                reason=decision.reason,
                trace={"decision": decision.model_dump()},
            )
            return finish("escalated", "escalate", {"reason": decision.reason})

        # 7. Execute validated tool calls with idempotency
        primary_track_id = ready_items[0][0]
        executed: list[dict[str, Any]] = []
        try:
            for tc in decision.tool_calls:
                idem_key = make_idempotency_key(primary_track_id, tc.tool, tc.args)
                cached = self.db.check_idempotency(idem_key)
                if cached is not None:
                    executed.append({"cached": True, **cached})
                    continue
                res = execute_tool(self.db, trace_id, tc.tool, tc.args)
                self.db.record_idempotency(idem_key, trace_id, res)
                executed.append(res)
        except DatabaseUnavailableError as exc:
            self._emit_escalation(
                trace_id=trace_id,
                stage="database",
                reason=f"database failed during tool execution: {exc}",
            )
            return finish("escalated", "escalate", {"reason": "database failed during tool execution"})

        for tid, _ in ready_items:
            self.tracker.mark_processed(tid)

        matched_summary = [
            {"catalog_id": m.catalog_id, "similarity": round(m.similarity, 3)}
            for m in normalized_matches
            if m.catalog_id != "unknown"
        ]
        return finish(
            "ok",
            decision.action,
            {"executed": executed, "reason": decision.reason, "matched_items": matched_summary},
        )
