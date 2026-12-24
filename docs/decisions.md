# Architecture & Engineering Decisions (`decisions.md`)

## 1. SQLite & Local Processes instead of Docker Compose + PostgreSQL 16 (Phase 0–3)
- **Date:** 2026-12-16 (updated 2026-12-24)
- **Question:** Containerize every service with Docker Compose + PostgreSQL 16 now vs run native Python processes + SQLite on an 8 GB MacBook Air M2?
- **Options:** Full Docker Compose stack (6 containers + Postgres) vs native `.venv` + Homebrew Mosquitto + SQLite (`SwarmDatabase`).
- **Choice:** Native processes + SQLite for Phases 0–3; Docker Compose deferred as an optional Phase 4 packaging step.
- **Why:** Docker Desktop VM + Postgres reserves 1.5–2.5 GB of RAM on an 8 GB M2 laptop, causing heavy swap thrashing when running `qwen2.5:1.5b` alongside DINOv2 and YOLO11n. SQLite (`database/store.py`) keeps the exact relational schema (`catalog`, `orders`, `events`, `alerts`, `traces`, `idempotency`), parameterized queries, and DB-down fault injection (`db.set_down(True)`).

## 2. Quantization Strategy (`Q4` Ollama GGUF for Child 3, FP32 CPU for Vision)
- **Date:** 2026-12-24
- **Question:** What precision/quantization to use for each child on 8 GB M2 CPU?
- **Choice:** Child 3 runs `qwen2.5:1.5b` quantized (`Q4_K_M` via Ollama, ~986 MB) with `OLLAMA_MAX_LOADED_MODELS=1` and `OLLAMA_KEEP_ALIVE=2m`; Child 1 (`yolo11n.pt`, 5.4 MB) and Child 2 (`facebook/dinov2-small`, 88 MB) run FP32 in PyTorch on CPU.
- **Why:** Quantizing the 1.5B LLM keeps its memory under ~1.3 GB so it coexists with Python/DINOv2/YOLO without OOM, while FP32 vision backbones are small enough (<100 MB total) that ONNX/INT8 export is deferred to Phase 4 unless latency becomes a bottleneck.

## 3. Training & Distillation Deferred Until Frozen Baseline Misses Target (Phase 0)
- **Date:** 2026-12-16 (updated 2026-12-24)
- **Question:** Fine-tune models immediately vs measure pretrained baselines first?
- **Options:** Immediate LoRA / metric-learning / YOLO fine-tuning vs frozen pretrained baseline first, followed by Mother-generated data (Phase 2) and LoRA/fine-tuning (Phase 3) only where metrics miss gate targets.
- **Choice:** Pretrained baseline in Phases 0–1; Mother distillation & LoRA/fine-tuning in Phases 2–3.
- **Why:** Establishing an honest frozen baseline first proves whether fine-tuning is actually needed and prevents claiming "distilled" performance before any training has run.

## 4. `orchestrator/rules.yaml` as Single Source of Truth for Thresholds
- **Date:** 2026-12-24
- **Question:** `eval/run_e2e.py` previously calibrated a threshold (`0.8973` on synthetic data) and overwrote `rules.c2_similarity_threshold` in memory, diverging from `orchestrator/rules.yaml` (`0.56` for real webcam photos).
- **Choice:** `SwarmRules.load("orchestrator/rules.yaml")` is the single source of truth across `run_swarm.py`, `eval/run_e2e.py`, `eval/run_child1_eval.py`, and `child2_matching/build_index.py`. Calibration only changes `rules.yaml` when explicitly requested via `--calibrate` / `--write-rules`.
- **Why:** Ensures offline evaluation numbers match live runtime behavior byte-for-byte.

## 5. CPU-Only Execution (`device="cpu"`) and Single Heavy Model at a Time
- **Date:** 2026-12-16
- **Question:** Run PyTorch/YOLO on MPS or CPU?
- **Choice:** `device="cpu"` for Child 1 and Child 2, and `OLLAMA_MAX_LOADED_MODELS=1` for Child 3.
- **Why:** Keeps memory predictable and avoids MPS/Metal unified-memory contention with Ollama on an 8 GB MacBook Air M2.

## 6. YOLO11n Full-Frame Crop Fallback + Person/Background Label Filtering
- **Date:** 2026-12-16 (updated 2026-12-17)
- **Question:** COCO-pretrained YOLO11n detects `person` or background furniture (`clock`, `chair`) during desk/webcam demos instead of custom items (`laptop-charger-01`, `pillow-04`, `steel-glass-03`).
- **Choice:** `YOLODetector` filters `DEFAULT_IGNORE_LABELS` and falls back to passing the full frame (`class="full_frame"`) to Child 2 when no valid object box meets `conf >= c1_ignore_below`.
- **Why:** Prevents background/person crops from poisoning DINOv2 matching, while still rejecting unknown/empty frames via motion check and Child 2 similarity thresholding (`"unknown"` -> `escalate`).

## 7. Mock vs Real Children (`Protocol` Abstraction)
- **Date:** 2026-12-16
- **Question:** How to keep unit tests fast while supporting real models?
- **Choice:** Every child exposes `infer()` behind a Python `Protocol` (`DetectorBackend`, `MatcherBackend`, `ReasonerBackend`). Unit tests (`tests/`) run deterministic `Mock*` backends in <1s; `eval/` and `run_swarm.py` swap in `YOLODetector`, `DINOv2Matcher`, and `OllamaReasoner` without touching contracts or orchestrator code.

## 8. Numpy Cosine Similarity Default on macOS (`faiss-cpu` vs `torch` OpenMP Conflict)
- **Date:** 2026-12-16
- **Question:** `faiss-cpu` and `torch` each ship an incompatible `libomp.dylib` on macOS ARM64, causing `OMP: Error #15` abort when both are imported in the same process.
- **Choice:** Default `DINOv2Matcher(..., use_faiss=None)` to `False` (numpy cosine dot product on L2-normalized embeddings) when `platform.system() == "Darwin"`, keeping `FAISS IndexFlatIP` active on Linux/Jetson.
- **Why:** Zero OpenMP crash, identical exact cosine similarity math, and sub-millisecond search over catalog sizes of 5–500 items.
