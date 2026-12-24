"""FastAPI server for PDF upload, grounded RAG chat, and diagram retrieval."""

import secrets
import string
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, field_validator

from tutor import (
    diagram_matcher,
    ollama_client,
    pdf_parser,
    pipeline,
    settings,
    text_splitter,
    vector_store,
)

app = FastAPI(title="AI Tutor API")
app.mount("/static", StaticFiles(directory="static"), name="static")

CATALOG: List[Dict[str, Any]] = diagram_matcher.load_catalog()
CATALOG_VECS: Optional[np.ndarray] = None

_ALPHABET = string.ascii_lowercase + string.digits


def _new_topic_id(length: int = 12) -> str:
    return "".join(secrets.choice(_ALPHABET) for _ in range(length))


class ChatRequest(BaseModel):
    topicId: str
    question: str

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2 or len(cleaned) > 500:
            raise ValueError("Question must be between 2 and 500 characters after trimming.")
        return cleaned


@app.get("/")
def serve_index() -> FileResponse:
    """Serve the single-page web UI."""
    return FileResponse("web/index.html")


@app.post("/upload")
async def upload_pdf(file: UploadFile = File(...)) -> Dict[str, Any]:
    """Upload, parse, chunk, and index a textbook PDF with SHA-256 deduplication."""
    filename = (file.filename or "").strip()
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    raw = await file.read()
    max_bytes = settings.MAX_UPLOAD_MB * 1024 * 1024
    if len(raw) > max_bytes:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {settings.MAX_UPLOAD_MB} MB.",
        )

    if not raw.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="File is not a valid PDF")

    file_hash = vector_store.sha256_bytes(raw)
    existing = vector_store.find_by_hash(file_hash)
    if existing is not None:
        existing_id, meta = existing
        return {
            "topicId": existing_id,
            "pages": meta["pages"],
            "chunks": meta["chunks"],
            "reused": True,
        }

    tmp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
            tmp.write(raw)
            tmp_path = Path(tmp.name)

        try:
            pages = pdf_parser.extract_pages(str(tmp_path))
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        chunks = text_splitter.split_pages(pages)
        if not chunks:
            raise HTTPException(status_code=422, detail="No text chunks could be extracted from PDF.")

        doc_texts = [f"search_document: {chk['text']}" for chk in chunks]
        vec_batches: List[np.ndarray] = []
        try:
            for start in range(0, len(doc_texts), 12):
                batch_vecs = ollama_client.embed_texts(doc_texts[start : start + 12])
                vec_batches.append(batch_vecs)
        except ollama_client.ModelBackendError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        vectors = np.vstack(vec_batches).astype(np.float32)
        topic_id = _new_topic_id()
        vector_store.save_topic(
            topic_id=topic_id,
            chunks=chunks,
            vectors=vectors,
            file_hash=file_hash,
            page_count=len(pages),
        )
        return {
            "topicId": topic_id,
            "pages": len(pages),
            "chunks": len(chunks),
            "reused": False,
        }
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink()


@app.post("/chat")
def chat_with_tutor(req: ChatRequest) -> Dict[str, Any]:
    """Answer a student question grounded in the uploaded chapter with optional diagram."""
    global CATALOG_VECS

    try:
        loaded = vector_store.load_topic(req.topicId)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if loaded is None:
        raise HTTPException(status_code=404, detail="Topic not found.")

    chunks, vecs = loaded

    try:
        res = pipeline.answer_question(req.question, chunks, vecs)
        image: Optional[Dict[str, Any]] = None
        if res["grounded"]:
            if CATALOG_VECS is None:
                CATALOG_VECS = diagram_matcher.index_catalog(CATALOG)
            image = diagram_matcher.select_diagram(
                question=req.question,
                answer_text=res["answer"],
                entries=CATALOG,
                catalog_vecs=CATALOG_VECS,
                grounded=True,
            )
    except ollama_client.ModelBackendError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    return {
        "answer": res["answer"],
        "image": image,
        "sources": res["sources"],
        "debug": {"top_score": round(float(res["top_score"]), 3)},
    }


@app.get("/images/{topic_id}")
def list_topic_images(topic_id: str) -> List[Dict[str, Any]]:
    """Return the curated diagram catalog for a valid uploaded topic."""
    try:
        loaded = vector_store.load_topic(topic_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if loaded is None:
        raise HTTPException(status_code=404, detail="Topic not found.")

    return [{**item, "url": f"/static/images/{item['filename']}"} for item in CATALOG]
