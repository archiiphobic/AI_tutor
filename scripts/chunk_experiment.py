"""Chunk-size ablation experiment comparing (80, 15), (140, 25), and (250, 45)."""

import sys
import time
from typing import Dict, List, Tuple

import numpy as np

from tutor import ollama_client, pdf_parser, settings, text_splitter

# 12 probes verified against samples/Sound.pdf: (query, expected_substring)
PROBES: List[Tuple[str, str]] = [
    ("What happens when a vibrating tuning fork touches a suspended table tennis ball?", "table tennis ball"),
    ("How does a stretched rubber band produce sound when plucked?", "rubber band"),
    ("How do human vocal cords produce voice?", "vocal cords"),
    ("What is a compression and what is a rarefaction in a sound wave?", "high pressure"),
    ("Why are sound waves called longitudinal waves?", "parallel"),
    ("How are frequency and time period related mathematically?", "hertz"),
    ("What is pitch and how does it relate to frequency?", "pitch"),
    ("What is the speed of sound in air at 0 degrees Celsius and 22 degrees Celsius?", "344"),
    ("What is the minimum distance required to hear a distinct echo at 22 degrees Celsius?", "17.2"),
    ("How does a stethoscope carry heartbeat sounds to a doctor's ears?", "stethoscope"),
    ("What is the audible frequency range for human beings?", "20 hz"),
    ("What are infrasonic and ultrasonic sound waves?", "infrasonic"),
]


def _embed_in_batches(texts: List[str], batch_size: int = 12) -> np.ndarray:
    batches: List[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batches.append(ollama_client.embed_texts(texts[start : start + batch_size]))
    return np.vstack(batches).astype(np.float32)


def run_experiment(pdf_path: str) -> List[Dict[str, object]]:
    pages = pdf_parser.extract_pages(pdf_path)
    q_vecs = _embed_in_batches([f"search_query: {q}" for q, _ in PROBES])

    configs = [(80, 15), (140, 25), (250, 45)]
    results: List[Dict[str, object]] = []

    for chunk_words, overlap_words in configs:
        t0 = time.perf_counter()
        chunks = text_splitter.split_pages(pages, chunk_words=chunk_words, overlap_words=overlap_words)
        vecs = _embed_in_batches([f"search_document: {c['text']}" for c in chunks])
        elapsed = time.perf_counter() - t0

        avg_words = sum(len(c["text"].split()) for c in chunks) / max(1, len(chunks))
        top1_hits = 0
        topk_hits = 0
        top1_sims: List[float] = []
        context_words: List[int] = []

        for idx, (_, expected) in enumerate(PROBES):
            scores = np.sum(vecs * q_vecs[idx], axis=1)
            ranked = np.argsort(-scores)[: settings.RETRIEVAL_K]
            top1_sims.append(float(scores[ranked[0]]))
            context_words.append(sum(len(chunks[int(r)]["text"].split()) for r in ranked))

            exp_lower = expected.lower()
            if exp_lower in chunks[int(ranked[0])]["text"].lower():
                top1_hits += 1
            if any(exp_lower in chunks[int(r)]["text"].lower() for r in ranked):
                topk_hits += 1

        results.append(
            {
                "config": f"({chunk_words}, {overlap_words})",
                "chunks": len(chunks),
                "avg_words": round(avg_words, 1),
                "top1_hit": f"{top1_hits}/{len(PROBES)}",
                "topk_hit": f"{topk_hits}/{len(PROBES)}",
                "avg_top1_sim": round(sum(top1_sims) / len(top1_sims), 4),
                "avg_ctx_words": round(sum(context_words) / len(context_words), 1),
                "index_time_s": round(elapsed, 2),
            }
        )

    print("| Config (Words, Overlap) | Chunks | Avg Words | Top-1 Hit | Top-K Hit | Avg Top-1 Sim | Avg Context Words | Index Time (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in results:
        print(
            f"| {r['config']} | {r['chunks']} | {r['avg_words']} | {r['top1_hit']} | "
            f"{r['topk_hit']} | {r['avg_top1_sim']:.4f} | {r['avg_ctx_words']} | {r['index_time_s']:.2f} |"
        )
    return results


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python -m scripts.chunk_experiment <pdf_path>")
        sys.exit(1)
    run_experiment(sys.argv[1])


if __name__ == "__main__":
    main()
