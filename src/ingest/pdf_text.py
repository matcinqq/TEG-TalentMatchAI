from __future__ import annotations

from pathlib import Path
from typing import Optional


def extract_text_from_pdf(path: str | Path, *, max_pages: Optional[int] = None) -> str:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"PDF not found: {p}")

    # 1) Try PyMuPDF (fitz)
    try:
        import fitz  # type: ignore

        doc = fitz.open(str(p))
        pages = range(len(doc))
        if max_pages is not None:
            pages = range(min(len(doc), max_pages))

        parts = []
        for i in pages:
            page = doc.load_page(i)
            parts.append(page.get_text("text"))
        text = "\n".join(parts)
        return _clean_text(text)
    except Exception:
        pass

    # 2) Try pdfplumber
    try:
        import pdfplumber  # type: ignore

        parts = []
        with pdfplumber.open(str(p)) as pdf:
            pages = pdf.pages
            if max_pages is not None:
                pages = pages[:max_pages]
            for page in pages:
                parts.append(page.extract_text() or "")
        text = "\n".join(parts)
        return _clean_text(text)
    except Exception as e:
        raise RuntimeError(
            "Could not extract text from PDF. Install pymupdf or pdfplumber."
        ) from e


def _clean_text(text: str) -> str:
    # Normalize whitespace but keep line breaks (important for CV sections)
    lines = []
    for line in text.splitlines():
        line = " ".join(line.split())
        if line.strip():
            lines.append(line.strip())
    return "\n".join(lines).strip()
