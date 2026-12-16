from __future__ import annotations

import json
from pathlib import Path

from contracts.schemas import (
    C1RequestPayload,
    C1ResultPayload,
    C2RequestPayload,
    C2ResultPayload,
    C3DecisionPayload,
    C3RequestPayload,
    Envelope,
    EscalationPayload,
    FramePayload,
    HealthPayload,
)


def export_all(out_dir: str | Path = "contracts") -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    models = {
        "envelope": Envelope,
        "frame": FramePayload,
        "c1_request": C1RequestPayload,
        "c1_result": C1ResultPayload,
        "c2_request": C2RequestPayload,
        "c2_result": C2ResultPayload,
        "c3_request": C3RequestPayload,
        "c3_decision": C3DecisionPayload,
        "health": HealthPayload,
        "escalation": EscalationPayload,
    }
    paths: list[Path] = []
    for name, model in models.items():
        p = out / f"{name}.schema.json"
        p.write_text(json.dumps(model.model_json_schema(), indent=2), encoding="utf-8")
        paths.append(p)
    return paths


if __name__ == "__main__":
    written = export_all()
    print(f"Exported {len(written)} schemas")
