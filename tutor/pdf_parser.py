"""Two-column PDF text extraction and textbook noise cleanup."""

import re
from typing import Any, Dict, List

import pymupdf

_NOISE_PATTERNS = [
    re.compile(r"^Reprint\s+\d{4}-\d{2}$", re.IGNORECASE),
    re.compile(r"^SCIENCE$", re.IGNORECASE),
    re.compile(r"^S?OUND$", re.IGNORECASE),
    re.compile(r"^\d{1,3}$"),
    # Page-1 file-path / timestamp artifacts (e.g. C:\...\ch11.pmd or 2024-05-12 10:30)
    re.compile(r"^(?:[A-Za-z]:\\|/).*\.(?:pmd|pdf|indd)$", re.IGNORECASE),
    re.compile(r"^\d{1,2}[-/]\d{1,2}[-/]\d{2,4}(?:\s+\d{1,2}:\d{2}(?::\d{2})?)?$"),
    re.compile(r"^Rationalised\s+\d{4}-\d{2}$", re.IGNORECASE),
]


def _is_noise_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return any(pat.match(stripped) for pat in _NOISE_PATTERNS)


def _clean_page_text(raw_blocks: List[str]) -> str:
    """Collapse consecutive repeated lines (overprinted bold) and strip running headers/footers."""
    cleaned_blocks: List[str] = []
    for block in raw_blocks:
        lines = block.splitlines()
        deduped: List[str] = []
        prev: str = ""
        for raw_line in lines:
            line = raw_line.strip()
            if not line:
                continue
            if _is_noise_line(line):
                continue
            if line == prev:
                continue
            deduped.append(line)
            prev = line
        if deduped:
            cleaned_blocks.append("\n".join(deduped))
    return "\n\n".join(cleaned_blocks).strip()


def extract_pages(pdf_path: str) -> List[Dict[str, Any]]:
    """Extract cleaned two-column reading-order text per page from a PDF."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as exc:
        raise ValueError(f"Unable to open PDF: {exc}") from exc

    try:
        if len(doc) == 0:
            raise ValueError("PDF has 0 pages.")

        pages: List[Dict[str, Any]] = []
        total_chars = 0

        for idx, page in enumerate(doc, start=1):
            mid = page.rect.width / 2.0
            blocks = page.get_text("blocks")
            text_blocks = [b for b in blocks if len(b) >= 7 and b[6] == 0 and str(b[4]).strip()]

            def _sort_key(b: Any) -> tuple:
                col = 0 if b[0] < mid - 20 else 1
                return (col, round(b[1]), b[0])

            ordered = sorted(text_blocks, key=_sort_key)
            cleaned = _clean_page_text([str(b[4]) for b in ordered])
            total_chars += len(cleaned)
            pages.append({"page": idx, "text": cleaned})

        if total_chars < 200:
            raise ValueError(
                "No selectable text found (scanned or image-only PDF). OCR is not supported."
            )

        return pages
    finally:
        doc.close()
