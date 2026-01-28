from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from src.baseline_rag.embedder import get_default_embedder

ID_RE = re.compile(r"\b(rfp_[a-zA-Z0-9_]+|rfp_gen_[a-zA-Z0-9_]+|p_gen_[a-zA-Z0-9_]+|p_[a-zA-Z0-9_]+)\b")
DATE_RE = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")


def _load_meta(meta_path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _looks_like_fte_query(q: str) -> bool:
    ql = (q or "").lower()
    if DATE_RE.search(ql):
        return True
    keywords = ["fte", "allocation", "alloc", "available", "availability", "free", "capacity", "wolne", "dostęp", "dostep"]
    return any(k in ql for k in keywords)


def retrieve(query: str, index_dir: Path, top_k: int = 5) -> List[Dict[str, Any]]:
    index_dir = Path(index_dir)
    meta_path = index_dir / "meta.jsonl"
    emb_path = index_dir / "emb.npy"

    meta = _load_meta(meta_path)
    emb = np.load(emb_path)  # [N, D]

    embedder = get_default_embedder()

    qmat = embedder.embed([query])  # [1, D]
    qv = np.array(qmat[0], dtype=np.float32)  # [D]
    qv = qv / (np.linalg.norm(qv) + 1e-12)

    emb_norm = emb / (np.linalg.norm(emb, axis=1, keepdims=True) + 1e-12)
    sims = emb_norm @ qv  # [N]

    top_k = max(1, int(top_k))

    # Base top-k
    base_idx = list(np.argsort(-sims)[:top_k])

    # Force include docs referenced by ID in query
    ids = set(ID_RE.findall(query or ""))
    if ids:
        doc_id_to_idx = {}
        for i, m in enumerate(meta):
            did = m.get("doc_id")
            if did:
                doc_id_to_idx[str(did)] = i
        forced = []
        for _id in ids:
            j = doc_id_to_idx.get(_id)
            if j is not None:
                forced.append(j)
        merged = []
        for j in forced + base_idx:
            if j not in merged:
                merged.append(j)
        base_idx = merged

    # NEW: if FTE-like query, ensure some assignment chunks are included
    if _looks_like_fte_query(query):
        assignment_mask = np.array([(m.get("source_type") == "assignment") for m in meta], dtype=bool)
        if assignment_mask.any():
            # take a few best assignment hits, then merge
            min_asg = min(3, top_k)  # keep it small to not drown context
            asg_idx = list(np.argsort(-sims[assignment_mask])[:min_asg])

            # map masked indices back to global indices
            asg_global = np.flatnonzero(assignment_mask)[asg_idx].tolist()

            merged = []
            for j in asg_global + base_idx:
                if j not in merged:
                    merged.append(j)
            base_idx = merged[: max(top_k, len(merged))]

    out: List[Dict[str, Any]] = []
    for i in base_idx[: max(top_k, len(base_idx))]:
        m = meta[int(i)]
        out.append({"score": float(sims[int(i)]), **m})
    return out
