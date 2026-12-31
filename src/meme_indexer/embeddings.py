"""Offline ONNX embedding engine powered by fastembed."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

from meme_indexer.config import EMBEDDING_MODEL, MODEL_CACHE_DIR
from meme_indexer.db import MemeDB


def vec_to_bytes(vec: np.ndarray) -> bytes:
    arr = np.asarray(vec, dtype=np.float32)
    return arr.tobytes()


def bytes_to_vec(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)


def _l2_normalize(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float32)
    if arr.ndim == 1:
        norm = float(np.linalg.norm(arr))
        return arr / norm if norm > 1e-12 else arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return arr / norms


def build_document_text(meme: dict[str, Any], is_e5: bool = False) -> str:
    """Build a compact semantic text representation for embedding a meme record."""
    name = meme.get("name", "")
    aliases = ", ".join(meme.get("aliases") or [])
    triggers = ", ".join(meme.get("trigger_words") or [])
    usage = meme.get("usage_guide", "")
    pillars = ", ".join(p.replace(":", " ") for p in (meme.get("pillars") or []))
    raw_snippet = (meme.get("raw_description") or "")[:240].strip()

    parts = [f"{name}."]
    if aliases:
        parts.append(f"Also known as: {aliases}.")
    if usage:
        parts.append(f"Usage: {usage}")
    if triggers:
        parts.append(f"Triggers: {triggers}.")
    if pillars:
        parts.append(f"Traits: {pillars}.")
    if raw_snippet and raw_snippet.lower() not in usage.lower():
        parts.append(raw_snippet)

    text = " ".join(parts).strip()
    return f"passage: {text}" if is_e5 else text


class OfflineEmbedder:
    """Lazy singleton wrapper around fastembed ONNX TextEmbedding for 100% offline search."""

    def __init__(self, model_name: str = EMBEDDING_MODEL, cache_dir: Path = MODEL_CACHE_DIR):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.is_e5 = "e5" in model_name.lower()
        self._model = None

    def _model_is_cached(self) -> bool:
        """Check whether the model files already exist inside cache_dir."""
        slug_part = self.model_name.split("/")[-1].lower()
        for child in self.cache_dir.rglob("*"):
            if child.is_file() and child.suffix == ".onnx" and slug_part in str(child).lower():
                return True
        return False

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        from fastembed import TextEmbedding

        local_only = self._model_is_cached() or os.environ.get("HF_HUB_OFFLINE") == "1"
        try:
            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
                local_files_only=local_only,
            )
        except TypeError:
            # Older fastembed builds without local_files_only kwarg.
            if local_only:
                os.environ.setdefault("HF_HUB_OFFLINE", "1")
            self._model = TextEmbedding(
                model_name=self.model_name,
                cache_dir=str(self.cache_dir),
            )
        except Exception:
            if local_only:
                # If a strict local load fails and offline mode isn't forced, surface clearly.
                if os.environ.get("HF_HUB_OFFLINE") == "1":
                    raise
                self._model = TextEmbedding(
                    model_name=self.model_name,
                    cache_dir=str(self.cache_dir),
                )
            else:
                raise
        return self._model

    def warmup(self) -> None:
        """Ensure the ONNX model is downloaded, cached, and ready for offline queries."""
        self.embed_query("warmup")

    def embed_documents(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        model = self._ensure_model()
        vecs = list(model.embed(texts, batch_size=batch_size))
        return _l2_normalize(np.vstack(vecs).astype(np.float32))

    def embed_query(self, query: str) -> np.ndarray:
        text = f"query: {query.strip()}" if self.is_e5 else query.strip()
        model = self._ensure_model()
        if hasattr(model, "query_embed"):
            vec = next(iter(model.query_embed(text)))
        else:
            vec = next(iter(model.embed([text])))
        return _l2_normalize(np.asarray(vec, dtype=np.float32))

    def reindex_missing(self, db: MemeDB, force: bool = False, batch_size: int = 32) -> int:
        missing = db.get_missing_embeddings(self.model_name, force=force)
        if not missing:
            return 0
        texts = [build_document_text(m, is_e5=self.is_e5) for m in missing]
        vecs = self.embed_documents(texts, batch_size=batch_size)
        pairs = [
            (int(m["id"]), vec_to_bytes(vecs[i]), self.model_name)
            for i, m in enumerate(missing)
        ]
        db.save_embeddings(pairs)
        return len(pairs)
