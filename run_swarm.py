from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from camera.service import CameraService
from child1_perception.service import Child1Service, MockDetector
from child2_matching.service import Child2Service, MockMatcher
from child3_action.service import Child3Service, MockReasoner
from common.bus import InMemoryBus, MessageBus, MqttBus
from database.store import SwarmDatabase
from orchestrator.pipeline import Orchestrator
from orchestrator.rules import SwarmRules


def _run_webcam_loop(
    cam: CameraService,
    orch: Orchestrator,
    db: SwarmDatabase,
    source: int,
    work_dir: Path,
) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam {source}")
    work_dir.mkdir(parents=True, exist_ok=True)
    last_banner = "Waiting for motion / item..."
    print("Live webcam swarm running. Press Q or ESC in the video window to stop.")
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.05)
                continue

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break

            if idx % 10 == 0:
                fpath = work_dir / "live_latest.jpg"
                cv2.imwrite(str(fpath), frame)
                tid = cam.publish_frame_file(fpath)
                for _ in range(100):
                    tr = db.get_trace(tid)
                    if tr is not None:
                        lats = json.loads(tr["latencies_json"])
                        payload = json.loads(tr["payload_json"])
                        reason = payload.get("details", {}).get("reason", "")
                        tot = lats.get("total_ms", 0.0)
                        deg = " | DEGRADED" if orch.degraded else ""
                        last_banner = f"{tr['action'].upper()} ({tr['status']}) {reason} [{tot:.0f}ms]{deg}"
                        print(f"[{tid[:8]}] {last_banner}")
                        break
                    time.sleep(0.03)
            idx += 1

            vis = frame.copy()
            color = (0, 0, 255) if orch.degraded else (0, 255, 0)
            cv2.rectangle(vis, (10, 10), (vis.shape[1] - 10, 56), (20, 20, 20), -1)
            cv2.putText(vis, last_banner[:70], (20, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
            cv2.imshow("Model Swarm Live", vis)
    finally:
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
    Child2Service(bus_c2, b2)
    Child3Service(bus_c3, b3)
    cam = CameraService(bus_cam)

    for b in buses:
        b.start()
    orch.start()
    time.sleep(0.2)

    try:
        if args.webcam:
            _run_webcam_loop(cam, orch, db, args.camera_source, Path("data/live_frames"))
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


if __name__ == "__main__":
    main()
