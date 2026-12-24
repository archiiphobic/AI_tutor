"""Hash-deduplicated local disk and in-memory vector store."""

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from tutor import settings

_TOPIC_CACHE: Dict[str, Tuple[List[Dict[str, Any]], np.ndarray]] = {}


def validate_topic_id(topic_id: str) -> str:
    """Validate topic_id to block path traversal and malformed IDs."""
    if not isinstance(topic_id, str) or not topic_id.isalnum() or not (8 <= len(topic_id) <= 32):
        raise ValueError("Invalid topicId")
    return topic_id


def sha256_bytes(raw: bytes) -> str:
    """Return the SHA-256 hex digest of raw bytes."""
    return hashlib.sha256(raw).hexdigest()


def reset_cache() -> None:
    """Clear the in-memory topic cache (used in tests and restart simulations)."""
    _TOPIC_CACHE.clear()


def _storage_root() -> Path:
    return Path(settings.STORAGE_DIR)


def find_by_hash(file_hash: str) -> Optional[Tuple[str, Dict[str, Any]]]:
    """Scan meta.json files in STORAGE_DIR for an existing topic with matching file_hash."""
    root = _storage_root()
    if not root.exists():
        return None
    for entry in sorted(root.iterdir()):
        if not entry.is_dir():
            continue
        meta_path = entry / "meta.json"
        if not meta_path.is_file():
            continue
        try:
            validate_topic_id(entry.name)
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            if isinstance(meta, dict) and meta.get("file_hash") == file_hash:
                return entry.name, meta
        except (ValueError, OSError, json.JSONDecodeError):
            continue
    return None


def save_topic(
    topic_id: str,
    chunks: List[Dict[str, Any]],
    vectors: np.ndarray,
    file_hash: str,
    page_count: int,
) -> None:
    """Persist topic chunks, float32 vectors, and metadata to disk and memory cache."""
    validate_topic_id(topic_id)
    topic_dir = _storage_root() / topic_id
    topic_dir.mkdir(parents=True, exist_ok=True)

    vecs_f32 = np.asarray(vectors, dtype=np.float32)

    with (topic_dir / "chunks.json").open("w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    np.save(topic_dir / "vectors.npy", vecs_f32)

    meta = {
        "topic_id": topic_id,
        "file_hash": file_hash,
        "pages": int(page_count),
        "chunks": len(chunks),
    }
    with (topic_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    _TOPIC_CACHE[topic_id] = (chunks, vecs_f32)


def load_topic(topic_id: str) -> Optional[Tuple[List[Dict[str, Any]], np.ndarray]]:
    """Load topic chunks and vectors from memory cache or disk; None if missing."""
    validate_topic_id(topic_id)
    if topic_id in _TOPIC_CACHE:
        return _TOPIC_CACHE[topic_id]

    topic_dir = _storage_root() / topic_id
    chunks_path = topic_dir / "chunks.json"
    vecs_path = topic_dir / "vectors.npy"
    if not chunks_path.is_file() or not vecs_path.is_file():
        return None

    with chunks_path.open("r", encoding="utf-8") as f:
        chunks = json.load(f)
    vecs = np.load(vecs_path).astype(np.float32)
    _TOPIC_CACHE[topic_id] = (chunks, vecs)
    return chunks, vecs
