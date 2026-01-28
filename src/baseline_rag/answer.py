from pathlib import Path
from typing import Any, Dict, List, Optional

from src.baseline_rag.retrieve import retrieve
from src.baseline_rag.azure_chat import AzureChatClient

SYSTEM = (
    "You are a business intelligence assistant.\n"
    "Use ONLY the provided context.\n"
    "If the context is missing facts, say you don't know.\n\n"
    "When the question involves availability/FTE in a date window:\n"
    "- Treat each 'ASSIGNMENTS' line as an allocation record.\n"
    "- An assignment overlaps the query window if its window intersects it.\n"
    "- For a person, busy_fte = sum(allocation_fte of overlapping assignments).\n"
    "- free_fte = 1.0 - busy_fte.\n"
    "- A person is available for >=X FTE if free_fte >= X.\n"
    "If multiple assignments exist for the same person, you MUST sum them.\n"
    "If you cannot find the necessary assignment lines in context, say you don't know.\n"
)


def _format_hit(i: int, h: Dict[str, Any]) -> str:
    source_type = h.get("source_type", "doc")
    doc_id = h.get("doc_id", "unknown")
    score = h.get("score", None)
    path = h.get("path", None)

    header_parts = [f"[{i}] ({source_type} {doc_id}"]
    if score is not None:
        header_parts.append(f"score={score:.4f}")
    if path:
        header_parts.append(f"path={path}")
    header = " ".join(header_parts) + ")"

    text = h.get("text", "")
    return f"{header}\n{text}".strip()


def rag_answer(
    question: str,
    index_dir: Path,
    top_k: int = 5,
    required_doc_ids: Optional[List[str]] = None,
    required_doc_queries: Optional[List[str]] = None,
) -> Dict[str, Any]:
    # 1) normal retrieval
    hits = retrieve(question, index_dir=index_dir, top_k=top_k)

    # 2) "pin" required documents into context (best-effort)
    #    This prevents cases where semantic retrieval returns rfp_001 instead of rfp_gen_001, etc.
    required_ids = [x for x in (required_doc_ids or []) if isinstance(x, str) and x.strip()]
    required_queries = [x for x in (required_doc_queries or []) if isinstance(x, str) and x.strip()]

    existing_ids = {h.get("doc_id") for h in hits if isinstance(h, dict) and h.get("doc_id")}

    def _try_fetch_one(query: str, want_id: Optional[str] = None) -> Optional[Dict[str, Any]]:
        try:
            extra = retrieve(query, index_dir=index_dir, top_k=5)
        except Exception:
            return None
        if not isinstance(extra, list) or not extra:
            return None
        if want_id:
            for eh in extra:
                if isinstance(eh, dict) and eh.get("doc_id") == want_id:
                    return eh
            return None  # <-- kluczowe: nie doklejaj "byle czego"
        return extra[0] if extra and isinstance(extra[0], dict) else None


    for rid in required_ids:
        if rid in existing_ids:
            continue
        eh = _try_fetch_one(rid, want_id=rid)
        if isinstance(eh, dict):
            hits.append(eh)
            if eh.get("doc_id"):
                existing_ids.add(eh.get("doc_id"))

    for rq in required_queries:
        eh = _try_fetch_one(rq, want_id=None)
        if isinstance(eh, dict) and (eh.get("doc_id") not in existing_ids):
            hits.append(eh)
            if eh.get("doc_id"):
                existing_ids.add(eh.get("doc_id"))

    context = "\n\n".join(_format_hit(i + 1, h) for i, h in enumerate(hits))

    chat = AzureChatClient()
    out = chat.complete(
        system=SYSTEM,
        user=f"Context:\n{context}\n\nQuestion:\n{question}",
    )

    return {
        "question": question,
        "answer": out.get("text", ""),
        "top_k": int(top_k),
        "hits": hits,
        "usage": out.get("usage"),
    }
