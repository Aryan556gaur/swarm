from __future__ import annotations

import json
import platform
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

from contracts.schemas import C2RequestItem, MatchItem


class DINOv2Matcher:
    """Real Child 2 matcher: DINOv2-small on CPU + FAISS IndexFlatIP (numpy cosine fallback)."""

    def __init__(
        self,
        index_dir: str | Path = "data/index",
        model_name: str = "facebook/dinov2-small",
        model_version: str = "child2-dinov2s-v1",
        similarity_threshold: float = 0.75,
        use_faiss: bool | None = None,
    ) -> None:
        self.index_dir = Path(index_dir)
        self.model_name = model_name
        self.model_version = model_version
        self.similarity_threshold = similarity_threshold
        # On macOS, faiss-cpu and torch ship separate libomp.dylib copies; default to numpy cosine on Darwin.
        if use_faiss is None:
            use_faiss = platform.system() != "Darwin"
        self._faiss_mod: Any = None
        if use_faiss:
            try:
                import faiss  # type: ignore

                self._faiss_mod = faiss
            except ImportError:
                self._faiss_mod = None
        self.use_faiss = self._faiss_mod is not None

        self.processor = AutoImageProcessor.from_pretrained(model_name, token=False)
        self.model = AutoModel.from_pretrained(model_name, token=False).to("cpu")
        self.model.eval()

        self.labels: list[str] = []
        self.embeddings: np.ndarray | None = None
        self._faiss_index: Any = None
        if (self.index_dir / "embeddings.npy").exists():
            self.load_index(self.index_dir)

    @torch.inference_mode()
    def embed_image(self, image: Image.Image) -> np.ndarray:
        inputs = self.processor(images=image.convert("RGB"), return_tensors="pt")
        inputs = {k: v.to("cpu") for k, v in inputs.items()}
        outputs = self.model(**inputs)
        cls_emb = outputs.last_hidden_state[:, 0, :].squeeze(0).cpu().numpy().astype(np.float32)
        norm = float(np.linalg.norm(cls_emb))
        if norm > 0.0:
            cls_emb = cls_emb / norm
        return cls_emb

    def embed_path(self, path: str | Path) -> np.ndarray:
        with Image.open(path) as img:
            return self.embed_image(img)

    def build_index_from_dir(self, catalog_dir: str | Path, save_dir: str | Path | None = None) -> int:
        cdir = Path(catalog_dir)
        out = Path(save_dir or self.index_dir)
        out.mkdir(parents=True, exist_ok=True)

        labels: list[str] = []
        vecs: list[np.ndarray] = []
        exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
        for item_dir in sorted(cdir.iterdir()):
            if not item_dir.is_dir():
                continue
            for img_path in sorted(item_dir.iterdir()):
                if img_path.suffix.lower() not in exts:
                    continue
                vecs.append(self.embed_path(img_path))
                labels.append(item_dir.name)

        if not vecs:
            raise ValueError(f"No images found under {cdir}")

        mat = np.stack(vecs).astype(np.float32)
        np.save(out / "embeddings.npy", mat)
        (out / "labels.json").write_text(json.dumps(labels, indent=2), encoding="utf-8")
        self._set_index(mat, labels)
        return len(labels)

    def _set_index(self, mat: np.ndarray, labels: list[str]) -> None:
        self.embeddings = mat.astype(np.float32)
        self.labels = labels
        if self.use_faiss and self._faiss_mod is not None:
            idx = self._faiss_mod.IndexFlatIP(self.embeddings.shape[1])
            idx.add(self.embeddings)
            self._faiss_index = idx
        else:
            self._faiss_index = None

    def load_index(self, index_dir: str | Path) -> None:
        idir = Path(index_dir)
        mat = np.load(idir / "embeddings.npy").astype(np.float32)
        labels = json.loads((idir / "labels.json").read_text(encoding="utf-8"))
        self._set_index(mat, labels)

    def match_embedding(self, vec: np.ndarray) -> tuple[str, float]:
        if self.embeddings is None or not self.labels:
            return "unknown", 0.0
        q = vec.astype(np.float32).reshape(1, -1)
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q, 1)
            sim = float(scores[0][0])
            idx = int(indices[0][0])
        else:
            sims = self.embeddings @ q.T
            idx = int(np.argmax(sims))
            sim = float(sims[idx, 0])
        if idx < 0 or idx >= len(self.labels):
            return "unknown", 0.0
        cid = self.labels[idx] if sim >= self.similarity_threshold else "unknown"
        return cid, max(-1.0, min(1.0, sim))

    def infer(self, crops: list[C2RequestItem]) -> list[MatchItem]:
        results: list[MatchItem] = []
        for crop in crops:
            if not Path(crop.crop_ref).exists():
                results.append(
                    MatchItem(bbox=crop.bbox, catalog_id="unknown", similarity=0.0, crop_ref=crop.crop_ref)
                )
                continue
            vec = self.embed_path(crop.crop_ref)
            cid, sim = self.match_embedding(vec)
            results.append(
                MatchItem(bbox=crop.bbox, catalog_id=cid, similarity=sim, crop_ref=crop.crop_ref)
            )
        return results

    def benchmark_crop(self, crop_path: str | Path, runs: int = 50, warmup: int = 5) -> dict[str, float]:
        times_ms: list[float] = []
        with Image.open(crop_path) as img:
            rgb = img.convert("RGB")
            for i in range(warmup + runs):
                t0 = time.perf_counter()
                vec = self.embed_image(rgb)
                self.match_embedding(vec)
                dt = (time.perf_counter() - t0) * 1000.0
                if i >= warmup:
                    times_ms.append(dt)
        arr = np.array(times_ms, dtype=np.float64)
        return {
            "runs": float(runs),
            "mean_ms": float(np.mean(arr)),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
        }
