from __future__ import annotations

import argparse
import json
import sqlite3
import time
from pathlib import Path


def render_snapshot(db_path: Path, limit: int = 10) -> str:
    if not db_path.exists():
        return f"Database not found yet: {db_path} (run the swarm first)."

    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        events = conn.execute(
            "SELECT event_id, catalog_id, event_type, note, created_at FROM events ORDER BY event_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        alerts = conn.execute(
            "SELECT alert_id, level, message, created_at FROM alerts ORDER BY alert_id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        traces = conn.execute(
            "SELECT trace_id, status, action, latencies_json, model_versions_json, created_at FROM traces ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        tot_events = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        tot_alerts = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
        tot_traces = conn.execute("SELECT COUNT(*) FROM traces").fetchone()[0]
    finally:
        conn.close()

    lines = [
        f"=== SWARM DATABASE SNAPSHOT ({db_path}) ===",
        f"Totals -> Traces: {tot_traces} | Events: {tot_events} | Alerts: {tot_alerts}",
        "",
        "--- Recent Events (Tool: log_event) ---",
    ]
    if not events:
        lines.append("  (none yet)")
    for r in events:
        lines.append(
            f"  #{r['event_id']} | {r['created_at']} | {r['catalog_id']:18s} | {r['event_type']:10s} | {r['note']}"
        )

    lines.append("")
    lines.append("--- Recent Alerts (Tool: raise_alert) ---")
    if not alerts:
        lines.append("  (none yet)")
    for r in alerts:
        lines.append(f"  #{r['alert_id']} | {r['created_at']} | {r['level']:8s} | {r['message']}")

    lines.append("")
    lines.append("--- Recent Traces (Per-Stage Latencies & Models) ---")
    if not traces:
        lines.append("  (none yet)")
    for r in traces:
        lats = json.loads(r["latencies_json"])
        vers = json.loads(r["model_versions_json"])
        c1 = f"{lats.get('c1_ms', 0):.0f}ms" if "c1_ms" in lats else "-"
        c2 = f"{lats.get('c2_ms', 0):.0f}ms" if "c2_ms" in lats else "-"
        c3 = f"{lats.get('c3_ms', 0):.0f}ms" if "c3_ms" in lats else "-"
        tot = f"{lats.get('total_ms', 0):.0f}ms"
        lines.append(
            f"  {r['trace_id'][:8]} | {r['status']:9s} | {r['action']:8s} | "
            f"C1={c1} C2={c2} C3={c3} Tot={tot} | models={vers}"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect logged swarm events, alerts, and traces in SQLite.")
    parser.add_argument("--db-path", type=Path, default=Path("data/swarm.db"))
    parser.add_argument("--limit", type=int, default=8)
    parser.add_argument("--watch", action="store_true", help="Refresh view every 1 second.")
    args = parser.parse_args()

    if not args.watch:
        print(render_snapshot(args.db_path, args.limit))
        return

    try:
        while True:
            print("\033[2J\033[H" + render_snapshot(args.db_path, args.limit), flush=True)
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
