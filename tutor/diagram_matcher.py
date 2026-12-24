"""Automatic diagram catalog indexing, scoring, and threshold-gated selection."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from tutor import ollama_client, settings

_REQUIRED_KEYS = ("id", "filename", "title", "keywords", "description")


def load_catalog(path: str = "data/images.json") -> List[Dict[str, Any]]:
    """Load diagram catalog metadata and verify all referenced image files exist."""
    catalog_path = Path(path)
    if not catalog_path.is_file():
        raise FileNotFoundError(f"Diagram catalog not found: {path}")

    with catalog_path.open("r", encoding="utf-8") as f:
        entries = json.load(f)

    if not isinstance(entries, list):
        raise ValueError("Diagram catalog must be a JSON list.")

    for entry in entries:
        for key in _REQUIRED_KEYS:
            if key not in entry:
                raise ValueError(f"Diagram catalog entry missing required key: {key}")
        img_path = Path("static") / "images" / entry["filename"]
        if not img_path.is_file():
            raise FileNotFoundError(f"Diagram image file missing: {img_path}")

    return entries


def format_catalog_text(entry: Dict[str, Any]) -> str:
    """Format a catalog entry for embedding (intentionally excludes filename)."""
    keywords = ", ".join(entry.get("keywords", []))
    return f"search_document: {entry['title']} | {keywords} | {entry['description']}"


def index_catalog(entries: List[Dict[str, Any]]) -> np.ndarray:
    """Embed all catalog entries into an L2-normalized float32 matrix."""
    if not entries:
        return np.empty((0, 0), dtype=np.float32)
    texts = [format_catalog_text(e) for e in entries]
    return ollama_client.embed_texts(texts)


def score_catalog(
    question: str,
    answer_text: str,
    entries: List[Dict[str, Any]],
    catalog_vecs: np.ndarray,
) -> np.ndarray:
    """Score each catalog diagram using weighted question+answer cosine similarity and keyword tie-breaker."""
    if not entries or catalog_vecs.size == 0:
        return np.empty((0,), dtype=np.float32)

    q_vecs = ollama_client.embed_texts(
        [
            f"search_query: {question}",
            f"search_query: {answer_text[:400]}",
        ]
    )
    q_sim = np.sum(catalog_vecs * q_vecs[0], axis=1)
    a_sim = np.sum(catalog_vecs * q_vecs[1], axis=1)
    combined = 0.55 * q_sim + 0.45 * a_sim

    haystack = f"{question} {answer_text}".lower()
    bonuses = np.zeros(len(entries), dtype=np.float32)
    for idx, entry in enumerate(entries):
        hits = sum(1 for kw in entry.get("keywords", []) if kw.lower() in haystack)
        bonuses[idx] = min(0.075, 0.025 * hits)

    return (combined + bonuses).astype(np.float32)


def select_diagram(
    question: str,
    answer_text: str,
    entries: List[Dict[str, Any]],
    catalog_vecs: np.ndarray,
    grounded: bool = True,
) -> Optional[Dict[str, Any]]:
    """Select the single best diagram above DIAGRAM_MIN_SIM, or None."""
    if not grounded or not entries or catalog_vecs.size == 0:
        return None

    scores = score_catalog(question, answer_text, entries, catalog_vecs)
    if scores.size == 0:
        return None

    best_idx = int(np.argmax(scores))
    best_score = float(scores[best_idx])
    if best_score < settings.DIAGRAM_MIN_SIM:
        return None

    chosen = entries[best_idx]
    return {
        **chosen,
        "url": f"/static/images/{chosen['filename']}",
        "score": round(best_score, 3),
    }
