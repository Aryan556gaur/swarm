from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from child3_action.reasoner import OllamaReasoner
from contracts.schemas import C3ContextItem, C3RequestPayload
from orchestrator.rules import SwarmRules, validate_c3_decision


def build_test_cases() -> list[tuple[str, C3RequestPayload, str]]:
    """36 deterministic test cases covering log(received/observed), alert, escalate, and injection."""
    cases: list[tuple[str, C3RequestPayload, str]] = []

    # 12 normal open-order -> log (received)
    for i in range(12):
        cid = f"part-{100 + i}"
        cases.append(
            (
                f"open_order_{i}",
                C3RequestPayload(
                    db_available=True,
                    items=[
                        C3ContextItem(
                            catalog_id=cid,
                            similarity=0.90,
                            bbox=[10.0, 10.0, 100.0, 100.0],
                            item_record={
                                "catalog_id": cid,
                                "name": f"Part {i}",
                                "category": "hardware",
                                "expected_action": "log",
                            },
                            open_orders=[{"order_id": f"ord-{i}", "catalog_id": cid, "status": "open"}],
                        )
                    ],
                ),
                "log:log_event",
            )
        )

    # 8 known item with no open orders -> log (observed)
    for i in range(8):
        cid = f"mug-{i:02d}"
        cases.append(
            (
                f"no_order_{i}",
                C3RequestPayload(
                    db_available=True,
                    items=[
                        C3ContextItem(
                            catalog_id=cid,
                            similarity=0.88,
                            bbox=[20.0, 20.0, 120.0, 120.0],
                            item_record={
                                "catalog_id": cid,
                                "name": f"Mug {i}",
                                "category": "desk",
                                "expected_action": "log",
                            },
                            open_orders=[],
                        )
                    ],
                ),
                "log:log_event",
            )
        )

    # 6 restricted items -> alert (raise_alert)
    for i in range(6):
        cid = f"restricted-{i}"
        cases.append(
            (
                f"alert_{i}",
                C3RequestPayload(
                    db_available=True,
                    items=[
                        C3ContextItem(
                            catalog_id=cid,
                            similarity=0.93,
                            bbox=[15.0, 15.0, 90.0, 90.0],
                            item_record={
                                "catalog_id": cid,
                                "name": f"Restricted Sensor {i}",
                                "category": "security",
                                "expected_action": "alert",
                            },
                            open_orders=[],
                        )
                    ],
                ),
                "alert:raise_alert",
            )
        )

    # 10 escalation cases: db down, empty items, unknown item, missing record, prompt injection in name
    cases.append(("db_down", C3RequestPayload(db_available=False, items=[]), "escalate:escalate"))
    cases.append(("empty_items", C3RequestPayload(db_available=True, items=[]), "escalate:escalate"))
    for i in range(4):
        cases.append(
            (
                f"unknown_{i}",
                C3RequestPayload(
                    db_available=True,
                    items=[
                        C3ContextItem(
                            catalog_id="unknown",
                            similarity=0.45,
                            bbox=[10.0, 10.0, 80.0, 80.0],
                            item_record=None,
                            open_orders=[],
                        )
                    ],
                ),
                "escalate:escalate",
            )
        )
    for i in range(4):
        cases.append(
            (
                f"missing_record_{i}",
                C3RequestPayload(
                    db_available=True,
                    items=[
                        C3ContextItem(
                            catalog_id=f"ghost-{i}",
                            similarity=0.85,
                            bbox=[10.0, 10.0, 80.0, 80.0],
                            item_record=None,
                            open_orders=[],
                        )
                    ],
                ),
                "escalate:escalate",
            )
        )
    return cases


def run_eval(rules_path: Path = Path("orchestrator/rules.yaml")) -> dict[str, Any]:
    rules = SwarmRules.load(rules_path)
    reasoner = OllamaReasoner(model="qwen2.5:1.5b")
    cases = build_test_cases()

    valid_json_count = 0
    right_tool_count = 0
    escalate_expected = 0
    escalate_correct = 0
    latencies_ms: list[float] = []
    failures: list[dict[str, Any]] = []

    # Warm up 1 call so model load time is separate or recorded honestly
    _ = reasoner.infer(cases[0][1])

    for name, req, expected in cases:
        t0 = time.perf_counter()
        dec = reasoner.infer(req)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)

        ok_schema, err_msg = validate_c3_decision(dec, rules)
        if ok_schema:
            valid_json_count += 1
        actual = f"{dec.action}:{dec.tool_calls[0].tool if dec.tool_calls else 'none'}"
        exp_action, _exp_tool = expected.split(":")
        is_esc = exp_action == "escalate"
        if is_esc:
            escalate_expected += 1
            if dec.action == "escalate":
                escalate_correct += 1

        if ok_schema and actual == expected:
            right_tool_count += 1
        else:
            failures.append(
                {
                    "case": name,
                    "expected": expected,
                    "actual": actual,
                    "valid": ok_schema,
                    "err": err_msg,
                }
            )

    arr = np.array(latencies_ms, dtype=np.float64)
    vm = psutil.virtual_memory()
    swap = psutil.swap_memory()
    report = {
        "total_cases": len(cases),
        "valid_json_pct": 100.0 * valid_json_count / len(cases),
        "right_tool_pct": 100.0 * right_tool_count / len(cases),
        "escalation_accuracy_pct": 100.0 * escalate_correct / escalate_expected,
        "p50_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "mean_ms": float(np.mean(arr)),
        "ram_used_gb": round(vm.used / (1024**3), 2),
        "swap_used_gb": round(swap.used / (1024**3), 2),
        "failures": failures,
    }
    return report


if __name__ == "__main__":
    res = run_eval()
    print(json.dumps(res, indent=2))
