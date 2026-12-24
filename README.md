# Model Swarm (MacBook Air M2, 8 GB CPU Pretrained Baseline)

A hub-and-spoke, deterministic-orchestrator inspection swarm built around three single-job child services (`child1_perception`, `child2_matching`, `child3_action`), strict Pydantic message contracts (`extra="forbid"`), local Mosquitto MQTT / in-memory bus, and SQLite persistence.

> **Current Phase (Phase 0 — Pretrained Baseline):** All three children currently run **off-the-shelf pretrained models** (`yolo11n.pt`, `facebook/dinov2-small`, and zero-shot `qwen2.5:1.5b` via Ollama). No fine-tuning or Mother→Child distillation has been performed yet; distillation and targeted fine-tuning happen in Phases 2–3 only where the frozen real-data baseline misses gate targets.

## Architecture

```mermaid
flowchart LR
    Cam["Camera / Replay"] -->|"swarm/frames"| Orch["Orchestrator + rules.yaml"]
    Orch <-->|"swarm/c1/request & result"| C1["Child 1: YOLO11n Pretrained (CPU)"]
    Orch <-->|"swarm/c2/request & result"| C2["Child 2: DINOv2-small Pretrained + Cosine/FAISS"]
    Orch <-->|"swarm/c3/request & result"| C3["Child 3: Ollama qwen2.5:1.5b (Zero-Shot)"]
    Orch -->|"Safe queries + parameterized tools"| DB[("SQLite Store")]
    Orch -->|"swarm/escalations"| Esc["Escalations"]
    C1 & C2 & C3 -->|"swarm/health"| Orch
```

## Quick Start (One-Command Runs)

```bash
# 1. Unit, rules, MQTT, and failure-drill tests
.venv/bin/pytest -v && .venv/bin/ruff check .

# 2. Standalone Child 1 (YOLO11n recall/mAP@0.50 & latency) and Child 3 (Ollama qwen2.5:1.5b) evals
.venv/bin/python -m eval.run_child1_eval --images-dir data/real/val/iphone-02
OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=2m ollama serve &
.venv/bin/python -m eval.run_child3_eval

# 3. Full End-to-End pretrained baseline evaluation + failure drills -> eval/reports/<date>.md
# Uses c2_similarity_threshold from orchestrator/rules.yaml (pass --calibrate to re-tune on val+unknown)
.venv/bin/python -m eval.run_e2e --use-ollama

# 4. Capture your 4 real items (laptop-charger-01, iphone-02, steel-glass-03, pillow-04), eval & run live webcam
.venv/bin/python -m camera.collect_session --out-dir data/real --stage all
.venv/bin/python -m eval.run_e2e --real-dir data/real --calibrate --use-ollama
mosquitto -c deploy/mosquitto.conf &
.venv/bin/python run_swarm.py --webcam --mode real --index-dir data/real/index --bus mqtt
```

## Measured Pretrained Baseline Results (MacBook Air M2, 8 GB RAM, CPU-Only)

Measured on `2026-12-16` on the **synthetic 5-class session-split golden set** (see [eval/reports/2026-12-16.md](eval/reports/2026-12-16.md)). Note: that synthetic run calibrated threshold `0.8973`, whereas `orchestrator/rules.yaml` is currently set to `0.56` (single source of truth, tuned for the 4 real webcam items in `data/real/`).

| Component / Metric | Measured Result (Pretrained Baseline) | Notes |
|---|---|---|
| Child 1 (`YOLODetector` `yolo11n.pt`) | `34.0 ms` mean (`p50 33.9 ms`, `p95 35.0 ms`) | 50 runs, 5 warm-up ignored; full-frame fallback when COCO-80 misses custom items |
| Child 2 (`DINOv2Matcher` `dinov2-small`) | `33.7 ms` mean (`p50 33.2 ms`, `p95 36.6 ms`) | 50 runs, 5 warm-up ignored; numpy cosine on Darwin |
| Child 2 Validation (synthetic, thresh `0.8973`) | `100.0%` top-1 (25/25), `100.0%` unknown rejection (6/6) | Calibrated on synthetic validation + unknown splits |
| Child 3 (`OllamaReasoner` `qwen2.5:1.5b`) | `100.0%` valid JSON, `97.2%` right tool (35/36), `90.0%` escalation (9/10) | Zero-shot (`temp=0`); `p50 1008.3 ms`, `p95 1052.7 ms` |
| End-to-End Synthetic Golden Set (32 clips) | `84.4%` action accuracy (27/32), `100.0%` unknown rejection (5/5) | 0 forbidden tool calls; 5 misses were conservative escalations |
| End-to-End Latency (`p50` / `p95`) | `1133.1 ms` / `1338.2 ms` | Child 1 `35.7/52.8`, Child 2 `29.5/30.6`, Child 3 `1125.7/1279.0` |
| Memory Footprint | `3.76 GB` / `8.00 GB` RAM, `0.99 GB` swap | Single loaded LLM (`OLLAMA_MAX_LOADED_MODELS=1`) |
| Failure Drills | `4 / 4 PASS` | `child_down_degraded`, `db_down_escalate`, `malformed_oversized_drop`, `injection_note_blocked` |

## Limitations

- **Pretrained baseline only (no distillation yet):** Models are frozen pretrained weights; fine-tuning and Mother→Child distillation are scheduled for Phases 2–3.
- **Synthetic golden set in initial report:** [eval/reports/2026-12-16.md](eval/reports/2026-12-16.md) was measured on a deterministic 5-class synthetic dataset (`32` clips). Real-webcam golden set evaluation (`60–100` clips) is Phase 1.
- **CPU latency vs Jetson target:** Total E2E `p50` is `1.13 s` on M2 CPU (dominated by `qwen2.5:1.5b` at `1.13 s`), above the `<1 s` Jetson GPU target.
- **YOLO11n COCO classes:** Pretrained COCO weights do not cover custom parts like chargers/steel glasses reliably; `YOLODetector` ignores background/person classes and falls back to full-frame crops for Child 2.

## Project Layout

- `contracts/` — Strict Pydantic schemas + exported JSON Schemas (`*.schema.json`)
- `common/` — `InMemoryBus`, `MqttBus` (QoS 1), topic constants
- `camera/` — Frame publisher + motion score + `capture.py` + `collect_session.py`
- `child1_perception/` — `MockDetector`, `YOLODetector`, `Child1Service`
- `child2_matching/` — `MockMatcher`, `DINOv2Matcher`, `build_index.py`, `Child2Service`
- `child3_action/` — `MockReasoner`, `OllamaReasoner`, parameterized `tools.py`, `Child3Service`
- `orchestrator/` — `rules.yaml` (single source of truth), `SwarmRules`, `IoUTracker`, `Orchestrator`
- `database/` — Thread-safe `SwarmDatabase` (SQLite) + live `inspect.py` viewer
- `eval/` — `run_child1_eval.py`, `run_child3_eval.py`, `run_e2e.py`, `reports/`
- `deploy/` — `mosquitto.conf`
- `docs/` — `decisions.md`, `licenses.md`
- `tests/` — Contract, orchestrator rule, MQTT, and failure-drill tests
