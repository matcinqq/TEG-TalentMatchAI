from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from src.baseline_rag.build_corpus import build_corpus
from src.baseline_rag.embedder import get_default_embedder

from dotenv import load_dotenv
load_dotenv()


def _chunk_text(text: str, *, max_chars: int = 2000, overlap: int = 200) -> List[str]:
    text = (text or "").strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        j = min(n, i + max_chars)
        chunks.append(text[i:j])
        if j >= n:
            break
        i = max(0, j - overlap)
    return chunks


def _as_text_meta(chunk: Any) -> Tuple[str, Dict[str, Any]]:
    """
    build_corpus() returns DocChunk objects (with attributes), but keep dict support.
    Normalize to (text, meta dict).
    """
    if isinstance(chunk, dict):
        return str(chunk.get("text", "")), dict(chunk.get("meta", {}) or {})

    # build_corpus.DocChunk has fields: doc_id, source_type, source_path, chunk_id, text
    text = getattr(chunk, "text", "") or ""
    meta: Dict[str, Any] = {
        "doc_id": getattr(chunk, "doc_id", None),
        "source_type": getattr(chunk, "source_type", None),
        # answer.py expects "path"
        "path": getattr(chunk, "source_path", None),
        "chunk_id": getattr(chunk, "chunk_id", None),
    }
    return str(text), meta


def _rechunk_chunks(
    chunks: List[Any],
    *,
    max_chars: int,
    overlap: int,
) -> List[Tuple[str, Dict[str, Any]]]:
    """
    Split any overly long chunk.text into smaller chunks.
    Adds / updates:
      - doc_id suffix "#chunkN" if needed
      - parent_id preserving original doc_id when chunked
    """
    out: List[Tuple[str, Dict[str, Any]]] = []
    for ch in chunks:
        text, meta = _as_text_meta(ch)

        base_doc_id = str(meta.get("doc_id") or meta.get("id") or "")
        if not base_doc_id:
            base_doc_id = "doc_unknown"

        parts = _chunk_text(text, max_chars=max_chars, overlap=overlap)
        if len(parts) <= 1:
            meta.setdefault("doc_id", base_doc_id)
            out.append((text, meta))
            continue

        for k, part in enumerate(parts):
            m2 = dict(meta)
            m2["parent_id"] = base_doc_id
            m2["doc_id"] = f"{base_doc_id}#chunk{k}"
            out.append((part, m2))

    return out


def build_index(
    fixtures_dir: Path,
    out_dir: Path,
    *,
    chunk_max_chars: int = 2000,
    chunk_overlap: int = 200,
) -> Dict[str, Any]:
    fixtures_dir = Path(fixtures_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_chunks = build_corpus(fixtures_dir)
    chunks = _rechunk_chunks(raw_chunks, max_chars=chunk_max_chars, overlap=chunk_overlap)

    embedder = get_default_embedder()

    texts = [t for (t, _m) in chunks]

    # IMPORTANT: meta must include text because answer.py builds context from hit["text"]
    metas: List[Dict[str, Any]] = []
    for (t, m) in chunks:
        m2 = dict(m)
        # ensure expected keys exist
        if not m2.get("doc_id"):
            m2["doc_id"] = "doc_unknown"
        if "text" not in m2:
            m2["text"] = t
        metas.append(m2)

    # FIX: embedder.embed expects List[str] and returns (N, D)
    emb = embedder.embed(texts)
    emb = np.array(emb, dtype=np.float32)

    np.save(out_dir / "emb.npy", emb)

    meta_path = out_dir / "meta.jsonl"
    with meta_path.open("w", encoding="utf-8") as f:
        for m in metas:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    return {
        "chunks": len(chunks),
        "embedding_dim": int(emb.shape[1]) if emb.ndim == 2 else None,
        "out_dir": str(out_dir),
        "chunk_max_chars": chunk_max_chars,
        "chunk_overlap": chunk_overlap,
    }


if __name__ == "__main__":
    summary = build_index(
        fixtures_dir=Path("data/fixtures"),
        out_dir=Path("data/rag_index"),
    )
    print(summary)
