"""HTTP client for Ollama embedding and chat endpoints with offline fake mode."""

import hashlib
import re
from typing import List

import httpx
import numpy as np

from tutor import settings


class ModelBackendError(RuntimeError):
    """Raised when the Ollama backend is unreachable, times out, or returns an error."""


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize rows of a 2D float32 array with a zero-norm guard."""
    if matrix.size == 0:
        return matrix.astype(np.float32)
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    safe_norms = np.maximum(norms, 1e-12)
    return (matrix / safe_norms).astype(np.float32)


_STOPWORDS = frozenset(
    {"a", "an", "the", "is", "are", "was", "were", "of", "in", "on", "to", "for", "and", "or", "what", "how", "why", "when", "does", "do", "it"}
)


def _fake_embed_texts(texts: List[str], dim: int = 256) -> np.ndarray:
    """Generate deterministic L2-normalized hashed token float32 vectors for offline tests."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_idx, text in enumerate(texts):
        raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
        tokens = [t for t in raw_tokens if t not in _STOPWORDS] or raw_tokens or ["_empty_"]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            mat[row_idx, bucket] += sign
        # Also hash adjacent word bigrams to reward phrase overlap
        for i in range(len(tokens) - 1):
            bigram = f"{tokens[i]}_{tokens[i + 1]}"
            digest = hashlib.sha256(bigram.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "big") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            mat[row_idx, bucket] += 0.75 * sign
    return _l2_normalize(mat)


def embed_texts(texts: List[str]) -> np.ndarray:
    """Embed a list of strings into L2-normalized float32 vectors."""
    if not texts:
        return np.empty((0, 0), dtype=np.float32)

    if settings.FAKE_MODELS:
        return _fake_embed_texts(texts)

    url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/embed"
    payload = {"model": settings.EMBED_MODEL, "input": texts}
    try:
        resp = httpx.post(url, json=payload, timeout=120.0)
        resp.raise_for_status()
        data = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise ModelBackendError(f"Ollama embed request failed: {exc}") from exc

    embeddings = data.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != len(texts):
        raise ModelBackendError("Ollama embed response missing expected 'embeddings' list.")

    try:
        arr = np.asarray(embeddings, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ModelBackendError(f"Malformed embedding vectors from Ollama: {exc}") from exc

    if arr.ndim != 2:
        raise ModelBackendError("Ollama embed response did not form a 2D matrix.")

    return _l2_normalize(arr)


def _fake_generate_reply(user_prompt: str) -> str:
    """Build a deterministic grounded reply from the EXCERPTS block for offline tests."""
    marker = "EXCERPTS:\n"
    q_marker = "\n\nSTUDENT QUESTION:"
    start = user_prompt.find(marker)
    end = user_prompt.find(q_marker)
    if start == -1 or end == -1:
        return "That information is not covered in this chapter."

    excerpts_block = user_prompt[start + len(marker) : end].strip()
    if not excerpts_block:
        return "That information is not covered in this chapter."

    lines = [ln.strip() for ln in excerpts_block.splitlines() if ln.strip() and not ln.strip().startswith("[Page ")]
    if not lines:
        return "That information is not covered in this chapter."

    snippet = " ".join(lines)
    words = snippet.split()[:45]
    return "Based on the chapter: " + " ".join(words)


def generate_reply(system_prompt: str, user_prompt: str) -> str:
    """Generate a chat completion from Ollama (or deterministic fake mode)."""
    if settings.FAKE_MODELS:
        return _fake_generate_reply(user_prompt)

    url = f"{settings.OLLAMA_BASE_URL.rstrip('/')}/api/chat"
    payload = {
        "model": settings.CHAT_MODEL,
        "stream": False,
        "options": {"temperature": 0.15, "num_ctx": 4096},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    try:
        resp = httpx.post(url, json=payload, timeout=120.0)
        resp.raise_for_status()
        data = resp.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise ModelBackendError(f"Ollama chat request failed: {exc}") from exc

    message = data.get("message")
    if not isinstance(message, dict) or not isinstance(message.get("content"), str):
        raise ModelBackendError("Ollama chat response missing 'message.content'.")

    return message["content"].strip()
