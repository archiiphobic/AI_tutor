"""Sentence-aware overlapping text splitter with numbered section tracking."""

import re
from typing import Any, Dict, List, Optional

from tutor import settings

_HEADING_RE = re.compile(r"^(\d+(?:\.\d+)+)\s+([A-Za-z].+)$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def _split_long_sentence(sentence: str, max_words: int) -> List[str]:
    """Split a single sentence that exceeds max_words into word-bounded pieces."""
    words = sentence.split()
    if len(words) <= max_words:
        return [sentence]
    pieces: List[str] = []
    for start in range(0, len(words), max_words):
        pieces.append(" ".join(words[start : start + max_words]))
    return pieces


def _extract_sentences(paragraph: str, max_words: int) -> List[str]:
    """Join soft-wrapped lines inside a paragraph and split into bounded sentences."""
    joined = re.sub(r"\s+", " ", paragraph.strip())
    if not joined:
        return []
    raw_sentences = _SENTENCE_SPLIT_RE.split(joined)
    result: List[str] = []
    for sent in raw_sentences:
        sent = sent.strip()
        if not sent:
            continue
        result.extend(_split_long_sentence(sent, max_words))
    return result


def split_pages(
    pages: List[Dict[str, Any]],
    chunk_words: Optional[int] = None,
    overlap_words: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Split extracted pages into overlapping, section-aware textbook chunks."""
    target_words = chunk_words if chunk_words is not None else settings.CHUNK_SIZE_WORDS
    overlap = overlap_words if overlap_words is not None else settings.CHUNK_OVERLAP_WORDS

    chunks: List[Dict[str, Any]] = []
    current_section = "Chapter Overview"
    buffer_sentences: List[str] = []
    buffer_pages: List[int] = []

    def _flush(carry_overlap: bool) -> None:
        nonlocal buffer_sentences, buffer_pages
        if not buffer_sentences:
            return
        text = " ".join(buffer_sentences).strip()
        word_count = len(text.split())
        if word_count >= 15 or not chunks:
            chunks.append(
                {
                    "id": f"chk_{len(chunks):03d}",
                    "text": text,
                    "pages": sorted(set(buffer_pages)),
                    "section": current_section,
                }
            )
        if carry_overlap and overlap > 0:
            words = text.split()
            tail = " ".join(words[-overlap:])
            buffer_sentences = [tail] if tail else []
            buffer_pages = [buffer_pages[-1]] if buffer_pages else []
        else:
            buffer_sentences = []
            buffer_pages = []

    for page_obj in pages:
        page_num = int(page_obj["page"])
        raw_text = str(page_obj.get("text", ""))
        paragraphs = re.split(r"\n\s*\n", raw_text)

        for para in paragraphs:
            lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            if not lines:
                continue

            # Check line-by-line for numbered headings embedded at paragraph starts
            pending_lines: List[str] = []
            for ln in lines:
                m = _HEADING_RE.match(ln)
                if m and len(ln.split()) <= 12 and not ln.endswith("?"):
                    if pending_lines:
                        for sent in _extract_sentences(" ".join(pending_lines), target_words):
                            current_wc = sum(len(s.split()) for s in buffer_sentences)
                            sent_wc = len(sent.split())
                            if buffer_sentences and current_wc + sent_wc > target_words:
                                _flush(carry_overlap=True)
                            buffer_sentences.append(sent)
                            buffer_pages.append(page_num)
                        pending_lines = []
                    _flush(carry_overlap=False)
                    current_section = f"{m.group(1)} {m.group(2).strip()}"
                    buffer_sentences.append(current_section + ".")
                    buffer_pages.append(page_num)
                else:
                    pending_lines.append(ln)

            if pending_lines:
                for sent in _extract_sentences(" ".join(pending_lines), target_words):
                    current_wc = sum(len(s.split()) for s in buffer_sentences)
                    sent_wc = len(sent.split())
                    if buffer_sentences and current_wc + sent_wc > target_words:
                        _flush(carry_overlap=True)
                    buffer_sentences.append(sent)
                    buffer_pages.append(page_num)

    _flush(carry_overlap=False)
    return chunks
