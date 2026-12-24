"""Offline unit tests for AI Tutor modules (FAKE_MODELS=True, tmp_path isolated)."""

import json
from pathlib import Path
from typing import Any, Dict

import httpx
import numpy as np
import pymupdf
import pytest

from tutor import (
    diagram_matcher,
    ollama_client,
    pdf_parser,
    pipeline,
    settings,
    text_splitter,
    vector_store,
)


@pytest.fixture(autouse=True)
def _offline_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "FAKE_MODELS", True)
    monkeypatch.setattr(settings, "STORAGE_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(settings, "TEXT_MIN_SIM", 0.30)
    monkeypatch.setattr(settings, "DIAGRAM_MIN_SIM", 0.25)
    vector_store.reset_cache()


def test_settings_defaults_types() -> None:
    assert isinstance(settings.RETRIEVAL_K, int) and settings.RETRIEVAL_K > 0
    assert isinstance(settings.CHUNK_SIZE_WORDS, int)
    assert isinstance(settings.CHUNK_OVERLAP_WORDS, int)
    assert isinstance(settings.MAX_UPLOAD_MB, int)


def test_ollama_client_fake_embed_normalized_and_empty() -> None:
    empty = ollama_client.embed_texts([])
    assert empty.shape == (0, 0)
    assert empty.dtype == np.float32

    vecs = ollama_client.embed_texts(["sound waves vibrate", "   "])
    assert vecs.shape == (2, 256)
    assert vecs.dtype == np.float32
    norms = np.linalg.norm(vecs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_ollama_client_zero_norm_guard() -> None:
    zeros = np.zeros((2, 4), dtype=np.float32)
    normed = ollama_client._l2_normalize(zeros)
    assert normed.dtype == np.float32
    assert np.all(np.isfinite(normed))
    assert np.all(normed == 0.0)


def test_ollama_client_backend_error_on_http_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "FAKE_MODELS", False)

    def _boom(*args: Any, **kwargs: Any) -> Any:
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr(httpx, "post", _boom)
    with pytest.raises(ollama_client.ModelBackendError):
        ollama_client.embed_texts(["hello"])
    with pytest.raises(ollama_client.ModelBackendError):
        ollama_client.generate_reply("sys", "user")


def test_pdf_parser_two_col_dedupe_noise_and_scanned_reject(tmp_path: Path) -> None:
    # Build a synthetic 2-column PDF with repeated bold header and noise lines
    pdf_path = tmp_path / "two_col.pdf"
    doc = pymupdf.open()
    page = doc.new_page(width=600, height=800)
    # Left column
    page.insert_text((40, 50), "SCIENCE")
    page.insert_text((40, 80), "11.1 Production of Sound")
    page.insert_text((40, 80), "11.1 Production of Sound")
    page.insert_textbox(
        pymupdf.Rect(40, 100, 260, 400),
        "Sound is produced by vibrating objects such as a bell or tuning fork. " * 4,
    )
    # Right column
    page.insert_text((330, 80), "Reprint 2024-25")
    page.insert_textbox(
        pymupdf.Rect(330, 100, 560, 400),
        "When the vibration stops, the sound also stops immediately. " * 4,
    )
    page.insert_text((300, 760), "128")
    doc.save(pdf_path)
    doc.close()

    pages = pdf_parser.extract_pages(str(pdf_path))
    assert len(pages) == 1
    txt = pages[0]["text"]
    assert "SCIENCE" not in txt
    assert "Reprint 2024-25" not in txt
    assert "\n128\n" not in txt
    assert txt.count("11.1 Production of Sound") == 1
    # Left column comes before right column
    assert txt.index("vibrating objects") < txt.index("vibration stops")

    # Scanned / low-text PDF (< 200 chars) should raise ValueError
    empty_pdf = tmp_path / "scanned.pdf"
    doc2 = pymupdf.open()
    p2 = doc2.new_page()
    p2.insert_text((50, 50), "Tiny text")
    doc2.save(empty_pdf)
    doc2.close()
    with pytest.raises(ValueError, match="OCR is not supported"):
        pdf_parser.extract_pages(str(empty_pdf))


def test_pdf_parser_real_sound_pdf_page5() -> None:
    sample = Path("samples/Sound.pdf")
    assert sample.is_file()
    pages = pdf_parser.extract_pages(str(sample))
    assert len(pages) >= 5
    page5 = pages[4]["text"]
    assert len(page5) > 200
    assert "Reprint" not in page5


def test_text_splitter_sections_overlap_long_sentence_and_short_filter() -> None:
    long_sent = " ".join(["wave"] * 45) + "."
    pages = [
        {
            "page": 1,
            "text": (
                "11.1 Production of Sound\n"
                "Sound is produced by vibrating objects in air and solids. "
                "Plucking a stretched rubber band makes it vibrate back and forth. "
                + long_sent
                + "\n\n11.2 Propagation of Sound\n"
                "Tiny.\n\n"
                "11.3 Reflection of Sound\n"
                "Sound bounces off hard surfaces like plywood and follows the laws of reflection."
            ),
        }
    ]
    chunks = text_splitter.split_pages(pages, chunk_words=30, overlap_words=8)
    assert len(chunks) >= 3
    sections = [c["section"] for c in chunks]
    assert "11.1 Production of Sound" in sections
    assert "11.3 Reflection of Sound" in sections
    # Tiny fragment under 15 words in 11.2 should be skipped
    assert "11.2 Propagation of Sound" not in sections
    # Each chunk stays reasonably bounded
    assert all(len(c["text"].split()) <= 45 for c in chunks)


def test_vector_store_traversal_dedup_and_reload() -> None:
    with pytest.raises(ValueError, match="Invalid topicId"):
        vector_store.validate_topic_id("../etc/passwd")
    with pytest.raises(ValueError, match="Invalid topicId"):
        vector_store.validate_topic_id("short")

    chunks = [{"id": "chk_000", "text": "Sound travels in waves.", "pages": [1], "section": "11.1"}]
    vecs = np.ones((1, 4), dtype=np.float32) * 0.5
    h = vector_store.sha256_bytes(b"pdf-bytes")
    vector_store.save_topic("abc123456789", chunks, vecs, h, page_count=1)

    found = vector_store.find_by_hash(h)
    assert found is not None
    assert found[0] == "abc123456789"
    assert found[1]["pages"] == 1

    vector_store.reset_cache()
    reloaded = vector_store.load_topic("abc123456789")
    assert reloaded is not None
    assert reloaded[0][0]["text"] == "Sound travels in waves."
    assert reloaded[1].dtype == np.float32


def test_pipeline_pre_and_post_llm_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [
        {"id": "chk_000", "text": "A vibrating tuning fork produces compressions and rarefactions.", "pages": [2], "section": "11.2"},
        {"id": "chk_001", "text": "Unrelated filler text about something else.", "pages": [3], "section": "11.3"},
    ]
    vecs = ollama_client.embed_texts([f"search_document: {c['text']}" for c in chunks])

    # Pre-LLM gate: high threshold blocks before generate_reply
    monkeypatch.setattr(settings, "TEXT_MIN_SIM", 0.99)
    called = {"count": 0}

    def _spy_generate(*args: Any, **kwargs: Any) -> str:
        called["count"] += 1
        return "Should not be called"

    monkeypatch.setattr(ollama_client, "generate_reply", _spy_generate)
    res_pre = pipeline.answer_question("tuning fork compressions", chunks, vecs)
    assert res_pre["grounded"] is False
    assert res_pre["answer"] == pipeline.REFUSAL_TEXT
    assert called["count"] == 0

    # Post-LLM gate: model returns refusal phrase -> normalized
    monkeypatch.setattr(settings, "TEXT_MIN_SIM", 0.10)
    monkeypatch.setattr(
        ollama_client,
        "generate_reply",
        lambda s, u: "Sorry, that information is not covered in this chapter at all.",
    )
    res_post = pipeline.answer_question("tuning fork compressions", chunks, vecs)
    assert res_post["grounded"] is False
    assert res_post["answer"] == pipeline.REFUSAL_TEXT
    assert res_post["sources"] == []


def test_diagram_matcher_catalog_scoring_and_gates(monkeypatch: pytest.MonkeyPatch) -> None:
    catalog = diagram_matcher.load_catalog()
    assert len(catalog) == 6
    img_005 = next(e for e in catalog if e["id"] == "img_005")
    blob = diagram_matcher.format_catalog_text(img_005).lower()
    assert "refraction" not in blob
    assert "rarefaction" in blob

    vecs = diagram_matcher.index_catalog(catalog)
    assert vecs.shape[0] == 6

    # grounded=False must short-circuit without calling embed_texts
    def _fail_embed(*args: Any, **kwargs: Any) -> np.ndarray:
        raise AssertionError("embed_texts should not be called when grounded=False")

    with monkeypatch.context() as mp:
        mp.setattr(ollama_client, "embed_texts", _fail_embed)
        assert diagram_matcher.select_diagram("school bell", "bell rings", catalog, vecs, grounded=False) is None

    # Check threshold cutoff
    monkeypatch.setattr(settings, "DIAGRAM_MIN_SIM", 0.99)
    assert diagram_matcher.select_diagram("school bell", "bell", catalog, vecs, grounded=True) is None

    # Check positive match and keyword bonus cap
    monkeypatch.setattr(settings, "DIAGRAM_MIN_SIM", 0.10)
    match = diagram_matcher.select_diagram(
        "How does a school bell produce sound when struck by a hammer?",
        "Striking the school bell causes vibrating metal to emit sound waves.",
        catalog,
        vecs,
        grounded=True,
    )
    assert match is not None
    assert match["id"] == "img_001"
    assert match["url"] == "/static/images/SchoolBellVibration.png"


def test_golden_json_schema_and_eval_override_restoration() -> None:
    golden_path = Path("tests/golden.json")
    assert golden_path.is_file()
    items = json.loads(golden_path.read_text(encoding="utf-8"))
    assert 20 <= len(items) <= 24
    for item in items:
        assert "id" in item and "question" in item and "expect_refusal" in item and "expect_image" in item

    # Verify eval.py restores settings overrides in finally
    from scripts import eval as eval_script

    orig_t = settings.TEXT_MIN_SIM
    orig_d = settings.DIAGRAM_MIN_SIM
    with pytest.raises(ValueError):
        eval_script.run_eval("nonexistent_file.pdf", text_min_sim=0.77, diagram_min_sim=0.88)
    assert settings.TEXT_MIN_SIM == orig_t
    assert settings.DIAGRAM_MIN_SIM == orig_d
