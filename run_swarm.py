from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import requests

from camera.service import CameraService, compute_motion_score
from child1_perception.service import Child1Service, MockDetector
from child2_matching.service import Child2Service, MockMatcher
from child3_action.service import Child3Service, MockReasoner
from common.bus import InMemoryBus, MessageBus, MqttBus
from database.store import SwarmDatabase
from orchestrator.pipeline import Orchestrator
from orchestrator.rules import SwarmRules


def _ensure_ollama(host: str = "http://127.0.0.1:11434") -> subprocess.Popen[bytes] | None:
    """Ensure local Ollama server is reachable; launch it if needed and installed."""
    try:
        r = requests.get(f"{host}/api/tags", timeout=1.5)
        if r.ok:
            return None
    except requests.RequestException:
        pass

    ollama_bin = shutil.which("ollama") or (
        "/opt/homebrew/bin/ollama" if Path("/opt/homebrew/bin/ollama").exists() else None
    )
    if not ollama_bin:
        raise RuntimeError("Ollama binary not found. Install Ollama and pull qwen2.5:1.5b.")

    env = os.environ.copy()
    env["OLLAMA_HOST"] = "127.0.0.1:11434"
    env["OLLAMA_MAX_LOADED_MODELS"] = "1"
    env["OLLAMA_KEEP_ALIVE"] = "2m"
    print("Starting Ollama server (qwen2.5:1.5b)...")
    proc = subprocess.Popen(
        [ollama_bin, "serve"],
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(40):
        try:
            if requests.get(f"{host}/api/tags", timeout=1.0).ok:
                print("Ollama server ready.")
                return proc
        except requests.RequestException:
            time.sleep(0.25)
    proc.terminate()
    raise RuntimeError("Timed out waiting for Ollama server to start.")


def _run_webcam_loop(
    cam: CameraService,
    orch: Orchestrator,
    db: SwarmDatabase,
    c2_service: Child2Service,
    source: int,
    work_dir: Path,
) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam {source}")
    work_dir.mkdir(parents=True, exist_ok=True)

    state_lock = threading.Lock()
    hud: dict[str, Any] = {
        "banner": "Hold an item up or press SPACE to scan",
        "sub": "Items: laptop-charger-01 | iphone-02 | steel-glass-03 | pillow-04",
        "color": (0, 220, 120),
        "busy": False,
        "db_down": False,
        "c2_silent": False,
        "last_scan_ts": 0.0,
    }
    force_scan = threading.Event()
    stop_ev = threading.Event()
    latest_frame: dict[str, Any] = {"img": None}
    prev_gray = {"img": None}

    def scan_worker() -> None:
        while not stop_ev.is_set():
            triggered = force_scan.wait(timeout=0.15)
            with state_lock:
                frame = None if latest_frame["img"] is None else latest_frame["img"].copy()
                c2_silent = hud["c2_silent"]
            if frame is None:
                continue

            now = time.monotonic()
            motion, prev_gray["img"] = compute_motion_score(prev_gray["img"], frame)
            # In live demo mode, re-scan on explicit SPACE, clear item swap (motion>=0.05), or 3s cooldown
            if not triggered:
                if motion < orch.rules.motion_min_score:
                    continue
                if (now - hud["last_scan_ts"]) < 2.5 and motion < 0.06:
                    continue

            force_scan.clear()
            with state_lock:
                hud["busy"] = True
                hud["last_scan_ts"] = now

            # Clear stale full-frame track so swapping items in front of camera always evaluates
            orch.tracker._tracks.clear()
            if c2_silent:
                orch._last_seen["child2_matching"] = orch.clock() - (orch.rules.child_timeout_seconds + 1.0)
                orch.check_health()

            fpath = work_dir / "live_latest.jpg"
            cv2.imwrite(str(fpath), frame)
            tid = cam.publish_frame_file(fpath, motion_score=1.0 if triggered else motion)

            for _ in range(150):
                tr = db.get_trace(tid)
                if tr is not None:
                    lats = json.loads(tr["latencies_json"])
                    payload = json.loads(tr["payload_json"])
                    details = payload.get("details", {})
                    reason = details.get("reason", tr["status"])
                    matched = details.get("matched_items", [])
                    item_str = ", ".join(
                        f"{m['catalog_id']}({m['similarity']:.2f})" for m in matched
                    )
                    tot = lats.get("total_ms", 0.0)
                    c1m = lats.get("c1_ms", 0.0)
                    c2m = lats.get("c2_ms", 0.0)
                    c3m = lats.get("c3_ms", 0.0)
                    deg = " | DEGRADED" if orch.degraded else ""
                    action = tr["action"].upper()
                    color = (0, 220, 120) if action == "LOG" else (0, 165, 255)
                    if action == "ESCALATE" or orch.degraded:
                        color = (0, 0, 255)
                    label = item_str if item_str else reason
                    banner = f"{action}: {label} ({tot:.0f}ms){deg}"
                    sub = (
                        f"C1:{c1m:.0f}ms C2:{c2m:.0f}ms C3:{c3m:.0f}ms | "
                        f"Events:{len(db.list_events())} Esc:{len(orch.escalations)}"
                    )
                    print(f"[{tid[:8]}] {banner} | {sub}")
                    with state_lock:
                        hud["banner"] = banner
                        hud["sub"] = sub
                        hud["color"] = color
                        hud["busy"] = False
                    break
                time.sleep(0.05)
            else:
                with state_lock:
                    hud["busy"] = False

    worker = threading.Thread(target=scan_worker, daemon=True)
    worker.start()
    print("Live webcam swarm running.")
    print("Hotkeys: SPACE=Scan now | D=Toggle DB down | K=Toggle C2 silent | R=Reset | Q=Quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.03)
                continue
            with state_lock:
                latest_frame["img"] = frame
                banner = hud["banner"]
                sub = hud["sub"]
                color = hud["color"]
                busy = hud["busy"]
                db_down = hud["db_down"]
                c2_silent = hud["c2_silent"]

            vis = frame.copy()
            h, w = vis.shape[:2]
            cv2.rectangle(vis, (10, 10), (w - 10, 92), (20, 20, 20), -1)
            status_tag = " [SCANNING...]" if busy else ""
            cv2.putText(vis, f"{banner[:62]}{status_tag}", (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.72, color, 2)
            cv2.putText(vis, sub[:82], (20, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (230, 230, 230), 1)

            drills = f"DB:{'DOWN' if db_down else 'UP'} | C2:{'SILENT' if c2_silent else 'OK'} | SPACE=Scan D=DB K=Child R=Reset Q=Quit"
            cv2.rectangle(vis, (10, h - 40), (w - 10, h - 10), (20, 20, 20), -1)
            cv2.putText(vis, drills, (20, h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 220, 255), 1)
            cv2.imshow("Model Swarm Live", vis)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                force_scan.set()
            elif key in (ord("d"), ord("D")):
                new_state = not db_down
                db.set_down(new_state)
                with state_lock:
                    hud["db_down"] = new_state
                print(f"[DRILL] DB set_down={new_state}")
                force_scan.set()
            elif key in (ord("k"), ord("K")):
                new_c2 = not c2_silent
                with state_lock:
                    hud["c2_silent"] = new_c2
                if new_c2:
                    orch._last_seen["child2_matching"] = orch.clock() - (orch.rules.child_timeout_seconds + 1.0)
                    orch.check_health()
                    with state_lock:
                        hud["banner"] = "DEGRADED: child2_matching silent > 2s"
                        hud["color"] = (0, 0, 255)
                else:
                    c2_service.publish_health()
                    with state_lock:
                        hud["banner"] = "RECOVERED: child2_matching healthy"
                        hud["color"] = (0, 220, 120)
                print(f"[DRILL] C2 silent={new_c2}, degraded={orch.degraded}")
            elif key in (ord("r"), ord("R")):
                db.set_down(False)
                c2_service.publish_health()
                orch.tracker._tracks.clear()
                with state_lock:
                    hud["db_down"] = False
                    hud["c2_silent"] = False
                    hud["banner"] = "Reset complete. Hold an item or press SPACE."
                    hud["color"] = (0, 220, 120)
    finally:
        stop_ev.set()
        force_scan.set()
        worker.join(timeout=2.0)
        cap.release()
        cv2.destroyAllWindows()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Model Swarm pipeline on a folder or live webcam.")
    parser.add_argument("--frames-dir", type=Path, default=None)
    parser.add_argument("--webcam", action="store_true", help="Run live webcam loop with status overlay.")
    parser.add_argument("--camera-source", type=int, default=0)
    parser.add_argument("--mode", choices=["mock", "real"], default="mock")
    parser.add_argument("--bus", choices=["memory", "mqtt"], default="memory")
    parser.add_argument("--mqtt-host", type=str, default="127.0.0.1")
    parser.add_argument("--mqtt-port", type=int, default=1883)
    parser.add_argument("--db-path", type=Path, default=Path("data/swarm.db"))
    parser.add_argument("--index-dir", type=Path, default=Path("data/real/index"))
    args = parser.parse_args()

    if not args.webcam and args.frames_dir is None:
        parser.error("Provide --frames-dir or --webcam")

    rules = SwarmRules.load("orchestrator/rules.yaml")
    db = SwarmDatabase(args.db_path)
    db.seed_sample_data()

    ollama_proc: subprocess.Popen[bytes] | None = None
    buses: list[MessageBus] = []
    if args.bus == "mqtt":
        bus_orch = MqttBus(args.mqtt_host, args.mqtt_port, client_id="orch")
        bus_c1 = MqttBus(args.mqtt_host, args.mqtt_port, client_id="c1")
        bus_c2 = MqttBus(args.mqtt_host, args.mqtt_port, client_id="c2")
        bus_c3 = MqttBus(args.mqtt_host, args.mqtt_port, client_id="c3")
        bus_cam = MqttBus(args.mqtt_host, args.mqtt_port, client_id="cam")
        buses = [bus_orch, bus_c1, bus_c2, bus_c3, bus_cam]
    else:
        shared = InMemoryBus()
        bus_orch = bus_c1 = bus_c2 = bus_c3 = bus_cam = shared
        buses = [shared]

    if args.mode == "real":
        from child1_perception.detector import YOLODetector
        from child2_matching.encoder import DINOv2Matcher
        from child3_action.reasoner import OllamaReasoner

        ollama_proc = _ensure_ollama()
        rules.c3_timeout_seconds = 45.0
        b1 = YOLODetector()
        b2 = DINOv2Matcher(index_dir=args.index_dir, similarity_threshold=rules.c2_similarity_threshold)
        b3 = OllamaReasoner()
    else:
        b1 = MockDetector()  # type: ignore[assignment]
        b2 = MockMatcher()  # type: ignore[assignment]
        b3 = MockReasoner()  # type: ignore[assignment]

    orch = Orchestrator(bus=bus_orch, db=db, rules=rules)
    Child1Service(bus_c1, b1)
    c2_service = Child2Service(bus_c2, b2)
    Child3Service(bus_c3, b3)
    cam = CameraService(bus_cam)

    for b in buses:
        b.start()
    orch.start()
    time.sleep(0.2)

    try:
        if args.webcam:
            _run_webcam_loop(cam, orch, db, c2_service, args.camera_source, Path("data/live_frames"))
        else:
            exts = {".jpg", ".jpeg", ".png"}
            frames = sorted(p for p in args.frames_dir.iterdir() if p.suffix.lower() in exts)  # type: ignore[union-attr]
            for f in frames:
                tid = cam.publish_frame_file(f)
                for _ in range(100):
                    if db.get_trace(tid) is not None:
                        break
                    time.sleep(0.05)
                print(tid, db.get_trace(tid))
    finally:
        orch.stop()
        for b in buses:
            b.stop()
        if ollama_proc is not None:
            ollama_proc.terminate()
            ollama_proc.wait(timeout=5)


if __name__ == "__main__":
    main()
