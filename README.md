# Model Swarm (MacBook Air M2, 8 GB CPU Build)

A hub-and-spoke, deterministic-orchestrator inspection swarm built around three single-job child services (`child1_perception`, `child2_matching`, `child3_action`), strict Pydantic message contracts (`extra="forbid"`), local Mosquitto MQTT / in-memory bus, and SQLite persistence.

## Architecture

```mermaid
flowchart LR
    Cam["Camera / Replay"] -->|"swarm/frames"| Orch["Orchestrator + rules.yaml"]
    Orch <-->|"swarm/c1/request & result"| C1["Child 1: YOLO11n (CPU)"]
    Orch <-->|"swarm/c2/request & result"| C2["Child 2: DINOv2-small + Cosine/FAISS"]
    Orch <-->|"swarm/c3/request & result"| C3["Child 3: Ollama qwen2.5:1.5b"]
    Orch -->|"Safe queries + parameterized tools"| DB[("SQLite Store")]
    Orch -->|"swarm/escalations"| Esc["Escalations"]
    C1 & C2 & C3 -->|"swarm/health"| Orch
```

## Quick Start (One-Command Runs)

```bash
# 1. Unit, rules, and failure-drill tests
.venv/bin/pytest -v && .venv/bin/ruff check .

# 2. Standalone Child 3 (Ollama qwen2.5:1.5b) evaluation (36 cases)
OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=2m ollama serve &
.venv/bin/python -m eval.run_child3_eval

# 3. Full End-to-End evaluation + failure drills -> eval/reports/<date>.md
.venv/bin/python -m eval.run_e2e --use-ollama

# 4. Capture your 4 real items (laptop-charger-01, iphone-02, steel-glass-03, pillow-04), eval & run live webcam
.venv/bin/python -m camera.collect_session --out-dir data/real --stage all
.venv/bin/python -m eval.run_e2e --real-dir data/real --use-ollama
mosquitto -c deploy/mosquitto.conf &
.venv/bin/python run_swarm.py --webcam --mode real --index-dir data/real/index --bus mqtt
```

## Measured Results (MacBook Air M2, 8 GB RAM, CPU-Only)

Measured on `2026-12-16` (see [eval/reports/2026-12-16.md](eval/reports/2026-12-16.md)):

| Component / Metric | Measured Result | Notes |
|---|---|---|
| Child 1 (`YOLODetector` `yolo11n.pt`) | `34.0 ms` mean (`p50 33.9 ms`, `p95 35.0 ms`) | 50 runs, 5 warm-up ignored; full-frame fallback |
| Child 2 (`DINOv2Matcher` `dinov2-small`) | `33.7 ms` mean (`p50 33.2 ms`, `p95 36.6 ms`) | 50 runs, 5 warm-up ignored; numpy cosine on Darwin |
| Child 2 Validation (session-split) | `100.0%` top-1 (25/25), `100.0%` unknown rejection (6/6) | Calibrated cosine threshold `0.8973` |
| Child 3 (`OllamaReasoner` `qwen2.5:1.5b`) | `100.0%` valid JSON, `97.2%` right tool (35/36), `90.0%` escalation (9/10) | `p50 1008.3 ms`, `p95 1052.7 ms` |
| End-to-End Golden Set (32 clips) | `84.4%` action accuracy (27/32), `100.0%` unknown rejection (5/5) | 0 forbidden tool calls; misses were conservative escalations |
| End-to-End Latency (`p50` / `p95`) | `1133.1 ms` / `1338.2 ms` | Child 1 `35.7/52.8`, Child 2 `29.5/30.6`, Child 3 `1125.7/1279.0` |
| Memory Footprint | `3.76 GB` / `8.00 GB` RAM, `0.99 GB` swap | Single loaded LLM (`OLLAMA_MAX_LOADED_MODELS=1`) |
| Failure Drills | `4 / 4 PASS` | `child_down_degraded`, `db_down_escalate`, `malformed_oversized_drop`, `injection_note_blocked` |

## Limitations

- **Synthetic golden set:** Tonight's E2E benchmark ran on a deterministic, session-split 5-class synthetic dataset (`32` clips). Capture real household/bench items via `camera/capture.py` and re-run `eval/run_e2e.py` to measure real-lens performance.
- **CPU latency vs Jetson target:** Total E2E `p50` is `1.13 s` on M2 CPU (dominated by `qwen2.5:1.5b` at `1.13 s`), slightly above the `<1 s` Jetson GPU target.
- **Zero-shot 1.5B LLM:** `qwen2.5:1.5b` without LoRA achieved `97.2%` on the 36-case suite (missed `empty_items` standalone, though the orchestrator blocks empty items before Child 3).
- **YOLO11n COCO classes:** Pretrained COCO weights do not cover arbitrary custom parts; `YOLODetector` falls back to passing the full frame when no box meets `conf >= 0.50`.

## Project Layout

- `contracts/` — Strict Pydantic schemas + exported JSON Schemas (`*.schema.json`)
- `common/` — `InMemoryBus`, `MqttBus` (QoS 1), topic constants
- `camera/` — Frame publisher + motion score + interactive webcam `capture.py`
- `child1_perception/` — `MockDetector`, `YOLODetector`, `Child1Service`
- `child2_matching/` — `MockMatcher`, `DINOv2Matcher`, `build_index.py`, `Child2Service`
- `child3_action/` — `MockReasoner`, `OllamaReasoner`, parameterized `tools.py`, `Child3Service`
- `orchestrator/` — `rules.yaml`, `SwarmRules`, `IoUTracker`, `Orchestrator`
- `database/` — Thread-safe `SwarmDatabase` (SQLite)
- `eval/` — `run_child3_eval.py`, `run_e2e.py`, `reports/`
- `deploy/` — `mosquitto.conf`
- `docs/` — `decisions.md`, `licenses.md`
- `tests/` — Contract, orchestrator rule, MQTT, and failure-drill tests
