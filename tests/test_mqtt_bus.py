from __future__ import annotations

import shutil
import socket
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from child1_perception.service import Child1Service, MockDetector
from child2_matching.service import Child2Service, MockMatcher
from child3_action.service import Child3Service, MockReasoner
from common.bus import MqttBus
from common.topics import TOPIC_FRAMES
from contracts.schemas import Envelope, FramePayload
from database.store import SwarmDatabase
from orchestrator.pipeline import Orchestrator
from orchestrator.rules import SwarmRules


def _find_mosquitto() -> str | None:
    return shutil.which("mosquitto") or (
        "/opt/homebrew/opt/mosquitto/sbin/mosquitto"
        if Path("/opt/homebrew/opt/mosquitto/sbin/mosquitto").exists()
        else None
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_mqtt_bus_e2e_pipeline(tmp_path: Path):
    mosq = _find_mosquitto()
    if not mosq:
        pytest.skip("mosquitto not installed")

    port = _free_port()
    conf = tmp_path / "mosq.conf"
    conf.write_text(f"listener {port} 127.0.0.1\nallow_anonymous true\n", encoding="utf-8")
    proc = subprocess.Popen(
        [mosq, "-c", str(conf)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        # Wait for broker port
        ready = False
        for _ in range(30):
            try:
                with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                    ready = True
                    break
            except OSError:
                time.sleep(0.1)
        if not ready:
            pytest.skip("mosquitto failed to bind localhost in this environment")

        bus_orch = MqttBus("127.0.0.1", port, client_id="orch-test")
        bus_c1 = MqttBus("127.0.0.1", port, client_id="c1-test")
        bus_c2 = MqttBus("127.0.0.1", port, client_id="c2-test")
        bus_c3 = MqttBus("127.0.0.1", port, client_id="c3-test")
        bus_cam = MqttBus("127.0.0.1", port, client_id="cam-test")

        db = SwarmDatabase(tmp_path / "mqtt.db")
        db.seed_sample_data()
        rules = SwarmRules.load(Path(__file__).resolve().parents[1] / "orchestrator" / "rules.yaml")

        orch = Orchestrator(bus=bus_orch, db=db, rules=rules)
        Child1Service(bus_c1, MockDetector(), crop_dir=tmp_path / "crops")
        Child2Service(bus_c2, MockMatcher(default_catalog_id="part-4471-b", default_similarity=0.92))
        Child3Service(bus_c3, MockReasoner())

        for b in (bus_orch, bus_c1, bus_c2, bus_c3, bus_cam):
            b.start()
        orch.start()
        time.sleep(0.3)

        frame_path = tmp_path / "f.jpg"
        img = np.full((100, 100, 3), 128, dtype=np.uint8)
        cv2.imwrite(str(frame_path), img)

        env = Envelope(
            producer="camera",
            model_version="camera-v1",
            payload=FramePayload(
                frame_path=str(frame_path),
                motion_score=0.5,
                width=100,
                height=100,
            ).model_dump(),
        )
        bus_cam.publish(TOPIC_FRAMES, env.model_dump())

        for _ in range(50):
            if db.get_trace(env.trace_id) is not None:
                break
            time.sleep(0.05)

        trace = db.get_trace(env.trace_id)
        assert trace is not None
        assert trace["status"] == "ok"
        assert len(db.list_events()) == 1

        orch.stop()
        for b in (bus_cam, bus_c3, bus_c2, bus_c1, bus_orch):
            b.stop()
    finally:
        proc.terminate()
        proc.wait(timeout=3)
