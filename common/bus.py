from __future__ import annotations

import json
import queue
import threading
from abc import ABC, abstractmethod
from collections import defaultdict
from collections.abc import Callable
from typing import Any

import paho.mqtt.client as mqtt

MessageHandler = Callable[[str, bytes], None]


class MessageBus(ABC):
    @abstractmethod
    def publish(self, topic: str, payload: dict[str, Any] | bytes | str) -> None: ...

    @abstractmethod
    def subscribe(self, topic: str, handler: MessageHandler) -> None: ...

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...


def _to_bytes(payload: dict[str, Any] | bytes | str) -> bytes:
    if isinstance(payload, bytes):
        return payload
    if isinstance(payload, str):
        return payload.encode("utf-8")
    return json.dumps(payload, separators=(",", ":")).encode("utf-8")


class InMemoryBus(MessageBus):
    """Thread-safe in-process pub/sub bus with an async dispatch queue."""

    def __init__(self, max_message_bytes: int = 262_144) -> None:
        self.max_message_bytes = max_message_bytes
        self._subs: dict[str, list[MessageHandler]] = defaultdict(list)
        self._lock = threading.Lock()
        self._q: queue.Queue[tuple[str, bytes] | None] = queue.Queue()
        self._running = False
        self._worker: threading.Thread | None = None

    def subscribe(self, topic: str, handler: MessageHandler) -> None:
        with self._lock:
            self._subs[topic].append(handler)

    def publish(self, topic: str, payload: dict[str, Any] | bytes | str) -> None:
        raw = _to_bytes(payload)
        if len(raw) > self.max_message_bytes:
            return
        if self._running:
            self._q.put((topic, raw))
        else:
            self._dispatch(topic, raw)

    def _dispatch(self, topic: str, raw: bytes) -> None:
        with self._lock:
            handlers = list(self._subs.get(topic, []))
        for h in handlers:
            h(topic, raw)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def _loop(self) -> None:
        while self._running:
            item = self._q.get()
            if item is None:
                break
            topic, raw = item
            self._dispatch(topic, raw)

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self._q.put(None)
        if self._worker is not None:
            self._worker.join(timeout=2.0)


class MqttBus(MessageBus):
    """Mosquitto MQTT bus using QoS 1 and a non-blocking callback queue."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 1883,
        client_id: str = "",
        max_message_bytes: int = 262_144,
    ) -> None:
        self.host = host
        self.port = port
        self.max_message_bytes = max_message_bytes
        self._subs: dict[str, list[MessageHandler]] = defaultdict(list)
        self._lock = threading.Lock()
        self._q: queue.Queue[tuple[str, bytes] | None] = queue.Queue()
        self._running = False
        self._worker: threading.Thread | None = None
        self._connected = threading.Event()
        self._client = mqtt.Client(
            callback_api_version=mqtt.CallbackAPIVersion.VERSION2,
            client_id=client_id or None,
        )
        self._client.on_connect = self._on_connect
        self._client.on_message = self._on_message

    def _on_connect(self, client: Any, userdata: Any, flags: Any, rc: Any, props: Any = None) -> None:
        with self._lock:
            topics = list(self._subs.keys())
        for t in topics:
            client.subscribe(t, qos=1)
        self._connected.set()

    def _on_message(self, client: Any, userdata: Any, msg: mqtt.MQTTMessage) -> None:
        if len(msg.payload) > self.max_message_bytes:
            return
        self._q.put((msg.topic, bytes(msg.payload)))

    def subscribe(self, topic: str, handler: MessageHandler) -> None:
        with self._lock:
            is_new = topic not in self._subs
            self._subs[topic].append(handler)
        if is_new and self._connected.is_set():
            self._client.subscribe(topic, qos=1)

    def publish(self, topic: str, payload: dict[str, Any] | bytes | str) -> None:
        raw = _to_bytes(payload)
        if len(raw) > self.max_message_bytes:
            return
        self._client.publish(topic, raw, qos=1)

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()
        self._client.connect(self.host, self.port, keepalive=30)
        self._client.loop_start()
        self._connected.wait(timeout=5.0)

    def _loop(self) -> None:
        while self._running:
            item = self._q.get()
            if item is None:
                break
            topic, raw = item
            with self._lock:
                handlers = list(self._subs.get(topic, []))
            for h in handlers:
                h(topic, raw)

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self._q.put(None)
        self._client.loop_stop()
        self._client.disconnect()
        if self._worker is not None:
            self._worker.join(timeout=2.0)
