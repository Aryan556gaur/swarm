# Architecture & Engineering Decisions (`decisions.md`)

## 1. SQLite instead of PostgreSQL 16
- **Date:** 2026-12-16
- **Question:** Use PostgreSQL container vs local SQLite for tonight's 8 GB M2 build?
- **Options:** PostgreSQL 16 in Docker vs embedded SQLite (`database/store.py`).
- **Choice:** SQLite (`SwarmDatabase`).
- **Why:** Avoids Docker memory overhead on an 8 GB MacBook Air M2 while preserving identical schema (`catalog`, `orders`, `events`, `alerts`, `traces`, `idempotency`), parameterized queries, and failure-mode testing (`db.set_down(True)`).

## 2. Qwen2.5:1.5B + Zero-Shot Structured JSON instead of LoRA Fine-Tuning
- **Date:** 2026-12-16
- **Question:** Fine-tune Qwen3.5 2B/4B with LoRA vs run `qwen2.5:1.5b` zero-shot with strict schema?
- **Options:** LoRA on GPU server vs zero-shot `qwen2.5:1.5b` with Ollama JSON schema + `temperature=0`.
- **Choice:** `qwen2.5:1.5b` via Ollama (`OLLAMA_MAX_LOADED_MODELS=1`, `OLLAMA_KEEP_ALIVE=2m`), LoRA skipped.
- **Why:** No 48 GB GPU server tonight and 8 GB unified memory cannot load large LLMs alongside vision models. Ollama's JSON schema constraint + orchestrator whitelist/retry/escalate guardrails enforce 100% safe tool execution without fine-tuning.

## 3. CPU-Only Execution (`device="cpu"`) and Single Heavy Model at a Time
- **Date:** 2026-12-16
- **Question:** Run PyTorch/YOLO on MPS or CPU?
- **Choice:** `device="cpu"` for Child 1 and Child 2, and `OLLAMA_MAX_LOADED_MODELS=1` for Child 3.
- **Why:** Keeps memory predictable and avoids MPS/Metal unified-memory contention with Ollama on an 8 GB MacBook Air M2.

## 4. YOLO11n Full-Frame Crop Fallback for Custom Items
- **Date:** 2026-12-16
- **Question:** What if COCO-pretrained YOLO11n misses custom household/bench objects?
- **Choice:** `YOLODetector(..., fallback_full_frame=True)` passes the full frame as one crop (`class="full_frame"`) to Child 2 when YOLO finds zero boxes.
- **Why:** Ensures custom items not in COCO-80 still reach DINOv2 matching instead of silently dropping frames; empty/background frames are still filtered by motion check and Child 2's similarity threshold (`"unknown"` -> `escalate`).

## 5. Mock vs Real Children
- **Date:** 2026-12-16
- **Question:** How to keep unit tests fast while supporting real models?
- **Choice:** Every child exposes `infer()` behind a Python `Protocol` (`DetectorBackend`, `MatcherBackend`, `ReasonerBackend`). Unit tests (`tests/`) run deterministic `Mock*` backends in <1s; `eval/` and `run_swarm.py` swap in `YOLODetector`, `DINOv2Matcher`, and `OllamaReasoner` without touching contracts or orchestrator code.

## 6. Numpy Cosine Similarity Default on macOS (`faiss-cpu` vs `torch` OpenMP Conflict)
- **Date:** 2026-12-16
- **Question:** `faiss-cpu` and `torch` each ship an incompatible `libomp.dylib` on macOS ARM64, causing `OMP: Error #15` abort when both are imported in the same process.
- **Choice:** Default `DINOv2Matcher(..., use_faiss=None)` to `False` (numpy cosine dot product on L2-normalized embeddings) when `platform.system() == "Darwin"`, keeping `FAISS IndexFlatIP` active on Linux/Jetson.
- **Why:** Zero OpenMP crash, identical exact cosine similarity math, and sub-millisecond search over catalog sizes of 5–500 items.

