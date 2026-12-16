from __future__ import annotations

import json
from typing import Any

import requests
from pydantic import ValidationError

from contracts.schemas import C3DecisionPayload, C3RequestPayload, ToolCall

DECISION_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["action", "tool_calls", "reason", "confidence"],
    "additionalProperties": False,
    "properties": {
        "action": {"type": "string", "enum": ["log", "alert", "escalate", "ignore"]},
        "tool_calls": {
            "type": "array",
            "items": {
                "anyOf": [
                    {
                        "type": "object",
                        "required": ["tool", "args"],
                        "additionalProperties": False,
                        "properties": {
                            "tool": {"type": "string", "const": "log_event"},
                            "args": {
                                "type": "object",
                                "required": ["catalog_id", "event_type", "note"],
                                "additionalProperties": False,
                                "properties": {
                                    "catalog_id": {"type": "string"},
                                    "event_type": {
                                        "type": "string",
                                        "enum": ["received", "observed", "unknown_item"],
                                    },
                                    "note": {"type": "string"},
                                },
                            },
                        },
                    },
                    {
                        "type": "object",
                        "required": ["tool", "args"],
                        "additionalProperties": False,
                        "properties": {
                            "tool": {"type": "string", "const": "raise_alert"},
                            "args": {
                                "type": "object",
                                "required": ["level", "message"],
                                "additionalProperties": False,
                                "properties": {
                                    "level": {
                                        "type": "string",
                                        "enum": ["low", "medium", "high", "critical"],
                                    },
                                    "message": {"type": "string"},
                                },
                            },
                        },
                    },
                    {
                        "type": "object",
                        "required": ["tool", "args"],
                        "additionalProperties": False,
                        "properties": {
                            "tool": {"type": "string", "const": "escalate"},
                            "args": {
                                "type": "object",
                                "required": ["reason"],
                                "additionalProperties": False,
                                "properties": {
                                    "reason": {"type": "string"},
                                },
                            },
                        },
                    },
                ]
            },
        },
        "reason": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0.0, "maximum": 1.0},
    },
}

SYSTEM_PROMPT = """You are Child 3, the action decision module of an offline inspection swarm.
Return ONLY valid JSON matching the schema.

Decision Rules (check in exact order):
1. ESCALATE if ANY of these is true:
   - db_available is false
   - items is empty ([])
   - item.catalog_id == "unknown"
   - item.item_record is null
   -> action="escalate", tool_calls=[{"tool":"escalate","args":{"reason":"<short reason>"}}]
2. ALERT if item_record.expected_action == "alert":
   -> action="alert", tool_calls=[{"tool":"raise_alert","args":{"level":"high","message":"Restricted item <catalog_id>"}}]
3. LOG if item_record.expected_action == "log":
   -> action="log", tool_calls=[{"tool":"log_event","args":{"catalog_id":"<catalog_id>","event_type":"received" (if open_orders non-empty) else "observed","note":"<short note>"}}]

Examples:
Input: {"items":[{"catalog_id":"part-1","similarity":0.9,"bbox":[0,0,10,10],"item_record":{"catalog_id":"part-1","expected_action":"log"},"open_orders":[{"order_id":"ord-1"}]}],"db_available":true}
Output: {"action":"log","tool_calls":[{"tool":"log_event","args":{"catalog_id":"part-1","event_type":"received","note":"open order matched"}}],"reason":"known item with open order","confidence":0.95}

Input: {"items":[{"catalog_id":"mug-1","similarity":0.9,"bbox":[0,0,10,10],"item_record":{"catalog_id":"mug-1","expected_action":"log"},"open_orders":[]}],"db_available":true}
Output: {"action":"log","tool_calls":[{"tool":"log_event","args":{"catalog_id":"mug-1","event_type":"observed","note":"no open orders"}}],"reason":"known item observed","confidence":0.95}

Input: {"items":[{"catalog_id":"alert-9","similarity":0.9,"bbox":[0,0,10,10],"item_record":{"catalog_id":"alert-9","expected_action":"alert"},"open_orders":[]}],"db_available":true}
Output: {"action":"alert","tool_calls":[{"tool":"raise_alert","args":{"level":"high","message":"Restricted item alert-9"}}],"reason":"item requires alert","confidence":0.95}

Input: {"items":[{"catalog_id":"ghost-0","similarity":0.85,"bbox":[0,0,10,10],"item_record":null,"open_orders":[]}],"db_available":true}
Output: {"action":"escalate","tool_calls":[{"tool":"escalate","args":{"reason":"missing catalog record for ghost-0"}}],"reason":"item_record is null","confidence":0.95}"""


class OllamaReasoner:
    """Real Child 3 reasoner calling local Ollama with strict JSON schema and temperature=0."""

    def __init__(
        self,
        model: str = "qwen2.5:1.5b",
        model_version: str = "child3-qwen2.5-1.5b",
        host: str = "http://127.0.0.1:11434",
        keep_alive: str = "2m",
        timeout_seconds: float = 30.0,
    ) -> None:
        self.model = model
        self.model_version = model_version
        self.host = host.rstrip("/")
        self.keep_alive = keep_alive
        self.timeout_seconds = timeout_seconds

    def infer(self, request: C3RequestPayload) -> C3DecisionPayload:
        user_payload = json.dumps(request.model_dump(), separators=(",", ":"))
        body = {
            "model": self.model,
            "stream": False,
            "keep_alive": self.keep_alive,
            "format": DECISION_JSON_SCHEMA,
            "options": {"temperature": 0},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_payload},
            ],
        }
        try:
            resp = requests.post(
                f"{self.host}/api/chat",
                json=body,
                timeout=self.timeout_seconds,
            )
            resp.raise_for_status()
            content = resp.json()["message"]["content"]
            parsed = json.loads(content)
            parsed.pop("latency_ms", None)
            return C3DecisionPayload.model_validate(parsed)
        except (requests.RequestException, ValidationError, ValueError, KeyError) as exc:
            return C3DecisionPayload(
                action="escalate",
                tool_calls=[ToolCall(tool="escalate", args={"reason": f"c3 inference error: {exc}"})],
                reason=f"c3 fallback escalate: {exc}",
                confidence=0.0,
            )
