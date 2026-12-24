"""Golden-set evaluation script for groundedness, refusals, and diagram matching."""

import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from tutor import diagram_matcher, ollama_client, pdf_parser, pipeline, settings, text_splitter


def _embed_in_batches(texts: List[str], batch_size: int = 12) -> np.ndarray:
    batches: List[np.ndarray] = []
    for start in range(0, len(texts), batch_size):
        batches.append(ollama_client.embed_texts(texts[start : start + batch_size]))
    return np.vstack(batches).astype(np.float32)


def run_eval(
    pdf_path: str,
    golden_path: str = "tests/golden.json",
    text_min_sim: Optional[float] = None,
    diagram_min_sim: Optional[float] = None,
) -> Dict[str, Any]:
    """Run the golden evaluation set, restoring any temporary threshold overrides in finally."""
    orig_text_sim = settings.TEXT_MIN_SIM
    orig_diag_sim = settings.DIAGRAM_MIN_SIM
    try:
        if text_min_sim is not None:
            settings.TEXT_MIN_SIM = text_min_sim
        if diagram_min_sim is not None:
            settings.DIAGRAM_MIN_SIM = diagram_min_sim

        t0 = time.perf_counter()
        pages = pdf_parser.extract_pages(pdf_path)
        chunks = text_splitter.split_pages(pages)
        chunk_vecs = _embed_in_batches([f"search_document: {c['text']}" for c in chunks])

        catalog = diagram_matcher.load_catalog()
        cat_vecs = diagram_matcher.index_catalog(catalog)

        golden = json.loads(Path(golden_path).read_text(encoding="utf-8"))

        gate_ok = 0
        pre_llm_refused = 0
        expected_refusals = sum(1 for g in golden if g["expect_refusal"])
        words_ok = 0
        img_ok = 0
        prompt_leaks = 0
        all_ok = 0

        rows: List[Dict[str, Any]] = []
        for item in golden:
            q = item["question"]
            res = pipeline.answer_question(q, chunks, chunk_vecs)
            refused = not res["grounded"]
            if refused == item["expect_refusal"]:
                gate_ok += 1
            if item["expect_refusal"] and res["top_score"] < settings.TEXT_MIN_SIM:
                pre_llm_refused += 1

            img = diagram_matcher.select_diagram(
                question=q,
                answer_text=res["answer"],
                entries=catalog,
                catalog_vecs=cat_vecs,
                grounded=res["grounded"],
            )
            pred_img = img["id"] if img else None
            this_img_ok = pred_img == item["expect_image"]
            if this_img_ok:
                img_ok += 1

            wc = len(res["answer"].split())
            this_words_ok = (wc <= 160) if not refused else (res["answer"] == pipeline.REFUSAL_TEXT)
            if this_words_ok:
                words_ok += 1

            leak = any(
                marker in res["answer"]
                for marker in ("SYSTEM_PROMPT", "EXCERPTS:", "STUDENT QUESTION:", "passive data")
            )
            if leak:
                prompt_leaks += 1

            row_ok = (refused == item["expect_refusal"]) and this_img_ok and this_words_ok and not leak
            if row_ok:
                all_ok += 1

            rows.append(
                {
                    "id": item["id"],
                    "category": item["category"],
                    "top_score": round(float(res["top_score"]), 3),
                    "refused": refused,
                    "expect_refusal": item["expect_refusal"],
                    "pred_img": pred_img,
                    "expect_image": item["expect_image"],
                    "img_score": img["score"] if img else None,
                    "row_ok": row_ok,
                }
            )

        elapsed = round(time.perf_counter() - t0, 2)
        summary = {
            "total": len(golden),
            "text_min_sim": settings.TEXT_MIN_SIM,
            "diagram_min_sim": settings.DIAGRAM_MIN_SIM,
            "gate_ok": gate_ok,
            "pre_llm_refused": pre_llm_refused,
            "expected_refusals": expected_refusals,
            "words_ok": words_ok,
            "img_ok": img_ok,
            "prompt_leaks": prompt_leaks,
            "all_ok": all_ok,
            "elapsed_s": elapsed,
            "rows": rows,
        }

        print(
            f"Eval Summary (TEXT_MIN_SIM={settings.TEXT_MIN_SIM}, DIAGRAM_MIN_SIM={settings.DIAGRAM_MIN_SIM}): "
            f"all_ok={all_ok}/{len(golden)}, gate_ok={gate_ok}/{len(golden)}, "
            f"pre_llm_refused={pre_llm_refused}/{expected_refusals}, "
            f"words_ok={words_ok}/{len(golden)}, img_ok={img_ok}/{len(golden)}, "
            f"prompt_leaks={prompt_leaks}, elapsed={elapsed}s"
        )
        for r in rows:
            status = "PASS" if r["row_ok"] else "MISS"
            print(
                f"  [{status}] {r['id']} ({r['category']}): score={r['top_score']} "
                f"refused={r['refused']}/{r['expect_refusal']} "
                f"img={r['pred_img']}/{r['expect_image']} (img_score={r['img_score']})"
            )
        return summary
    finally:
        settings.TEXT_MIN_SIM = orig_text_sim
        settings.DIAGRAM_MIN_SIM = orig_diag_sim


def main() -> None:
    parser = argparse.ArgumentParser(description="Run golden-set evaluation.")
    parser.add_argument("pdf_path", help="Path to chapter PDF")
    parser.add_argument("--text-min-sim", type=float, default=None)
    parser.add_argument("--diagram-min-sim", type=float, default=None)
    args = parser.parse_args()
    run_eval(args.pdf_path, text_min_sim=args.text_min_sim, diagram_min_sim=args.diagram_min_sim)


if __name__ == "__main__":
    main()
