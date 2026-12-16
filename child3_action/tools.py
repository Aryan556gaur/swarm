from __future__ import annotations

from typing import Any

from database.store import SwarmDatabase


def execute_tool(
    db: SwarmDatabase,
    trace_id: str,
    tool_name: str,
    args: dict[str, Any],
) -> dict[str, Any]:
    """Execute a validated whitelisted tool against SQLite using parameterized queries."""
    if tool_name == "log_event":
        event_id = db.log_event(
            trace_id=trace_id,
            catalog_id=str(args["catalog_id"]),
            event_type=str(args["event_type"]),
            note=str(args.get("note", "")),
        )
        return {"status": "ok", "event_id": event_id}

    if tool_name == "raise_alert":
        alert_id = db.raise_alert(
            trace_id=trace_id,
            level=str(args["level"]),
            message=str(args["message"]),
        )
        return {"status": "ok", "alert_id": alert_id}

    if tool_name == "escalate":
        return {"status": "escalated", "reason": str(args["reason"])}

    raise ValueError(f"unsupported tool: {tool_name}")
