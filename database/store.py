from __future__ import annotations

import json
import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class DatabaseUnavailableError(RuntimeError):
    """Raised when the database is disconnected or unreachable."""


def _now_iso() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


class SwarmDatabase:
    """Thread-safe SQLite store for catalog, orders, events, traces, and idempotency."""

    def __init__(self, db_path: str | Path = "data/swarm.db") -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._down = False
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def set_down(self, down: bool) -> None:
        self._down = down

    def is_available(self) -> bool:
        if self._down:
            return False
        try:
            with self._lock:
                self._conn.execute("SELECT 1")
            return True
        except sqlite3.Error:
            return False

    def _require_up(self) -> None:
        if self._down:
            raise DatabaseUnavailableError("database connection disabled")

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS catalog (
                    catalog_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    category TEXT NOT NULL DEFAULT 'part',
                    notes TEXT NOT NULL DEFAULT '',
                    expected_action TEXT NOT NULL DEFAULT 'log'
                );
                CREATE TABLE IF NOT EXISTS orders (
                    order_id TEXT PRIMARY KEY,
                    catalog_id TEXT NOT NULL,
                    expected_qty INTEGER NOT NULL DEFAULT 1,
                    received_qty INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'open'
                );
                CREATE TABLE IF NOT EXISTS events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT NOT NULL,
                    catalog_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    note TEXT NOT NULL DEFAULT '',
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    trace_id TEXT NOT NULL,
                    level TEXT NOT NULL,
                    message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS traces (
                    trace_id TEXT PRIMARY KEY,
                    frame_ts TEXT NOT NULL,
                    status TEXT NOT NULL,
                    action TEXT NOT NULL,
                    latencies_json TEXT NOT NULL,
                    model_versions_json TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS idempotency (
                    idempotency_key TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                """
            )
            self._conn.commit()

    def seed_sample_data(self) -> None:
        items = [
            ("part-4471-b", "Bracket 4471-B", "hardware", "Standard steel bracket", "log"),
            ("mug-blue-01", "Blue Ceramic Mug", "desk", "Personal mug", "log"),
            ("bottle-steel-02", "Steel Water Bottle", "desk", "Hydration bottle", "log"),
            ("charger-usbc-03", "USB-C Power Adapter", "electronics", "Laptop charger", "log"),
            ("notebook-spiral-04", "Spiral Notebook", "stationery", "Desk notebook", "log"),
            ("alert-item-99", "Restricted Sensor Module", "security", "Flag immediately", "alert"),
            ("laptop-charger-01", "Laptop Charger", "electronics", "Bench laptop power adapter", "log"),
            ("iphone-02", "iPhone", "electronics", "Mobile phone", "log"),
            ("steel-glass-03", "Steel Glass", "kitchen", "Stainless steel tumbler", "log"),
            ("pillow-04", "Pillow", "home", "Cushion pillow", "log"),
        ]
        orders = [
            ("ord-1001", "part-4471-b", 1, 0, "open"),
            ("ord-1002", "mug-blue-01", 1, 0, "open"),
            ("ord-1003", "bottle-steel-02", 2, 1, "open"),
            ("ord-1004", "charger-usbc-03", 1, 0, "open"),
            ("ord-2001", "laptop-charger-01", 1, 0, "open"),
        ]
        with self._lock:
            self._conn.executemany(
                "INSERT OR IGNORE INTO catalog(catalog_id, name, category, notes, expected_action) VALUES (?, ?, ?, ?, ?)",
                items,
            )
            self._conn.executemany(
                "INSERT OR IGNORE INTO orders(order_id, catalog_id, expected_qty, received_qty, status) VALUES (?, ?, ?, ?, ?)",
                orders,
            )
            self._conn.commit()

    def upsert_catalog_item(
        self,
        catalog_id: str,
        name: str,
        category: str = "item",
        notes: str = "",
        expected_action: str = "log",
    ) -> None:
        self._require_up()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO catalog(catalog_id, name, category, notes, expected_action)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(catalog_id) DO UPDATE SET
                    name=excluded.name,
                    category=excluded.category,
                    notes=excluded.notes,
                    expected_action=excluded.expected_action
                """,
                (catalog_id, name, category, notes, expected_action),
            )
            self._conn.commit()

    def upsert_order(
        self,
        order_id: str,
        catalog_id: str,
        expected_qty: int = 1,
        received_qty: int = 0,
        status: str = "open",
    ) -> None:
        self._require_up()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO orders(order_id, catalog_id, expected_qty, received_qty, status)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(order_id) DO UPDATE SET
                    catalog_id=excluded.catalog_id,
                    expected_qty=excluded.expected_qty,
                    received_qty=excluded.received_qty,
                    status=excluded.status
                """,
                (order_id, catalog_id, expected_qty, received_qty, status),
            )
            self._conn.commit()

    def get_item_safe(self, catalog_id: str) -> dict[str, Any] | None:
        """Return structured catalog fields ONLY — free-text notes are never exposed to C3."""
        self._require_up()
        with self._lock:
            row = self._conn.execute(
                "SELECT catalog_id, name, category, expected_action FROM catalog WHERE catalog_id = ?",
                (catalog_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_open_orders(self, catalog_id: str) -> list[dict[str, Any]]:
        self._require_up()
        with self._lock:
            rows = self._conn.execute(
                "SELECT order_id, catalog_id, expected_qty, received_qty, status FROM orders WHERE catalog_id = ? AND status = 'open'",
                (catalog_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def log_event(self, trace_id: str, catalog_id: str, event_type: str, note: str = "") -> int:
        self._require_up()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO events(trace_id, catalog_id, event_type, note, created_at) VALUES (?, ?, ?, ?, ?)",
                (trace_id, catalog_id, event_type, note, _now_iso()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def raise_alert(self, trace_id: str, level: str, message: str) -> int:
        self._require_up()
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO alerts(trace_id, level, message, created_at) VALUES (?, ?, ?, ?)",
                (trace_id, level, message, _now_iso()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def check_idempotency(self, key: str) -> dict[str, Any] | None:
        self._require_up()
        with self._lock:
            row = self._conn.execute(
                "SELECT result_json FROM idempotency WHERE idempotency_key = ?",
                (key,),
            ).fetchone()
        return json.loads(row["result_json"]) if row else None

    def record_idempotency(self, key: str, trace_id: str, result: dict[str, Any]) -> None:
        self._require_up()
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO idempotency(idempotency_key, trace_id, result_json, created_at) VALUES (?, ?, ?, ?)",
                (key, trace_id, json.dumps(result), _now_iso()),
            )
            self._conn.commit()

    def save_trace(
        self,
        trace_id: str,
        frame_ts: str,
        status: str,
        action: str,
        latencies: dict[str, float],
        model_versions: dict[str, str],
        payload: dict[str, Any],
    ) -> None:
        if self._down:
            return
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO traces(
                    trace_id, frame_ts, status, action,
                    latencies_json, model_versions_json, payload_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    trace_id,
                    frame_ts,
                    status,
                    action,
                    json.dumps(latencies),
                    json.dumps(model_versions),
                    json.dumps(payload),
                    _now_iso(),
                ),
            )
            self._conn.commit()

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM traces WHERE trace_id = ?", (trace_id,)).fetchone()
        return dict(row) if row else None

    def list_events(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM events ORDER BY event_id").fetchall()
        return [dict(r) for r in rows]

    def list_alerts(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM alerts ORDER BY alert_id").fetchall()
        return [dict(r) for r in rows]

    def list_traces(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM traces ORDER BY created_at").fetchall()
        return [dict(r) for r in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
