# Model & Dependency Licenses

| Component | Package / Model | License | Notes |
|---|---|---|---|
| Child 1 (Detector) | Ultralytics YOLO11n (`yolo11n.pt`) | AGPL-3.0 | Commercial distribution requires enterprise license or swapping to Apache-2.0 **RF-DETR** |
| Child 1 Alternative | RF-DETR | Apache-2.0 | Drop-in replacement via `DetectorBackend` if AGPL is unacceptable |
| Child 2 (Encoder) | Meta DINOv2-small (`facebook/dinov2-small`) | Apache-2.0 | Pretrained vision backbone, CPU inference |
| Child 2 (Index) | FAISS (`faiss-cpu`) | MIT | Similarity search (`IndexFlatIP`), numpy cosine fallback included |
| Child 3 (LLM) | Qwen2.5 1.5B (`qwen2.5:1.5b`) | Apache-2.0 | Quantized local inference via Ollama (MIT) |
| Message Bus | Eclipse Mosquitto + `paho-mqtt` | EPL-2.0 / EDL-1.0 | Local MQTT broker, QoS 1 |
| Runtime & Validation | Python 3.12, Pydantic, PyYAML, OpenCV | PSF / MIT / Apache-2.0 | Core orchestrator and camera pipeline |
| Storage | SQLite (Python stdlib) | Public Domain | Local single-file database |
