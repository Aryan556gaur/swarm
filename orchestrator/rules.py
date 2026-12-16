from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

from contracts.schemas import C3DecisionPayload, ToolCall


@dataclass
class ToolRule:
    required_args: list[str]
    optional_args: list[str] = field(default_factory=list)
    enums: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class SwarmRules:
    camera_source: int | str = 0
    motion_min_score: float = 0.02
    c1_ignore_below: float = 0.5
    c1_persist_min: float = 0.5
    c1_persist_max: float = 0.7
    c1_persist_frames: int = 3
    iou_match_threshold: float = 0.5
    track_ttl_seconds: float = 30.0
    c2_similarity_threshold: float = 0.75
    c3_max_retries: int = 1
    child_timeout_seconds: float = 2.0
    c3_timeout_seconds: float | None = None
    max_message_bytes: int = 262_144
    allowed_tools: dict[str, ToolRule] = field(default_factory=dict)
    action_tool_map: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path = "orchestrator/rules.yaml") -> SwarmRules:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        tools = {
            name: ToolRule(
                required_args=list(cfg.get("required_args", [])),
                optional_args=list(cfg.get("optional_args", [])),
                enums={k: list(v) for k, v in cfg.get("enums", {}).items()},
            )
            for name, cfg in data.get("allowed_tools", {}).items()
        }
        return cls(
            camera_source=data.get("camera_source", 0),
            motion_min_score=float(data.get("motion_min_score", 0.02)),
            c1_ignore_below=float(data.get("c1_ignore_below", 0.5)),
            c1_persist_min=float(data.get("c1_persist_min", 0.5)),
            c1_persist_max=float(data.get("c1_persist_max", 0.7)),
            c1_persist_frames=int(data.get("c1_persist_frames", 3)),
            iou_match_threshold=float(data.get("iou_match_threshold", 0.5)),
            track_ttl_seconds=float(data.get("track_ttl_seconds", 30.0)),
            c2_similarity_threshold=float(data.get("c2_similarity_threshold", 0.75)),
            c3_max_retries=int(data.get("c3_max_retries", 1)),
            child_timeout_seconds=float(data.get("child_timeout_seconds", 2.0)),
            max_message_bytes=int(data.get("max_message_bytes", 262_144)),
            allowed_tools=tools,
            action_tool_map={k: list(v) for k, v in data.get("action_tool_map", {}).items()},
        )


def validate_tool_call(call: ToolCall, rules: SwarmRules) -> tuple[bool, str]:
    rule = rules.allowed_tools.get(call.tool)
    if rule is None:
        return False, f"tool '{call.tool}' not in whitelist"

    allowed_keys = set(rule.required_args) | set(rule.optional_args)
    for req in rule.required_args:
        if req not in call.args or call.args[req] in (None, ""):
            return False, f"missing required arg '{req}' for tool '{call.tool}'"
    for key in call.args:
        if key not in allowed_keys:
            return False, f"unexpected arg '{key}' for tool '{call.tool}'"
    for enum_key, valid_vals in rule.enums.items():
        if enum_key in call.args and str(call.args[enum_key]) not in valid_vals:
            return False, f"invalid value '{call.args[enum_key]}' for '{enum_key}'"
    return True, "ok"


def validate_c3_decision(decision: C3DecisionPayload, rules: SwarmRules) -> tuple[bool, str]:
    expected_tools = rules.action_tool_map.get(decision.action)
    if expected_tools is None:
        return False, f"unknown action '{decision.action}'"

    if decision.action == "ignore":
        if decision.tool_calls:
            return False, "ignore action must not propose tool calls"
        return True, "ok"

    if not decision.tool_calls:
        return False, f"action '{decision.action}' requires at least one tool call"

    for tc in decision.tool_calls:
        ok, msg = validate_tool_call(tc, rules)
        if not ok:
            return False, msg
        if tc.tool not in expected_tools:
            return False, f"tool '{tc.tool}' inconsistent with action '{decision.action}'"
    return True, "ok"
