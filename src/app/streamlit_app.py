from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import streamlit as st
import yaml
from dotenv import load_dotenv

from src.graph.neo4j_client import Neo4jClient, Neo4jConfig
from src.baseline_rag.answer import rag_answer

# We reuse your router + GraphRAG execution from chat_cli.py
# (import path depends on where chat_cli.py lives in your repo)
try:
    # if you placed it in src/
    from src.chat_cli import route_query, handle_query  # type: ignore
except Exception:
    # fallback if chat_cli.py is in repo root
    from chat_cli import route_query, handle_query  # type: ignore

load_dotenv()


# ---------------------------
# Helpers
# ---------------------------

def _pretty(obj: Any) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


def _trim_hits(hits: List[Dict[str, Any]], k: int = 8, chars: int = 600) -> List[Dict[str, Any]]:
    out = []
    for h in (hits or [])[:k]:
        if not isinstance(h, dict):
            out.append({"text_excerpt": str(h)[:chars]})
            continue
        txt = h.get("text") or h.get("content") or h.get("chunk") or ""
        out.append(
            {
                "doc_id": h.get("doc_id") or h.get("id"),
                "source_type": h.get("source_type") or h.get("type"),
                "score": h.get("score"),
                "path": h.get("path"),
                "text_excerpt": str(txt)[:chars],
            }
        )
    return out


def _load_suite_questions(suite_path: Path) -> List[Tuple[str, str]]:
    """
    Returns list of (id, question)
    """
    if not suite_path.exists():
        return []
    with suite_path.open("r", encoding="utf-8") as f:
        suite = yaml.safe_load(f) or {}
    cases = suite.get("cases", []) or []
    out: List[Tuple[str, str]] = []
    for c in cases:
        cid = str(c.get("id", "")).strip()
        q = str(c.get("question", "")).strip()
        if cid and q:
            out.append((cid, q))
    return out


def _extract_required_doc_ids_from_text(text: str, dataset_dir: Optional[str]) -> List[str]:
    """
    Best-effort: in baseline vector mode we optionally "pin" doc ids if user included p_###, rfp_### etc.
    Assignments doc is pinned for temporal/scenario/fte-ish queries if dataset_dir points to fixtures directory.
    """
    t = (text or "").lower()
    required: List[str] = []

    # cheap ID spotting (matches your conventions)
    for token in t.replace(",", " ").split():
        if token.startswith("p_") and token[2:].isdigit():
            required.append(token)
        if token.startswith("rfp_") and token[4:].isdigit():
            required.append(token)

    # assignments doc heuristic: prefer existing file in dataset_dir
    assignments_doc_id = None
    if dataset_dir:
        p = Path(dataset_dir)
        if p.exists() and p.is_dir():
            for cand in [p / "assignments_gen_001.json", p / "assignments_001.json"]:
                if cand.exists():
                    assignments_doc_id = cand.stem
                    break
            if not assignments_doc_id:
                any_files = sorted(p.rglob("assignments_*.json"))
                if any_files:
                    assignments_doc_id = any_files[0].stem

    intent = route_query(text)
    if assignments_doc_id and (intent in {"counting", "temporal", "scenario"} or "fte" in t or "dostęp" in t or "dostep" in t):
        required.append(assignments_doc_id)

    # dedupe preserve order
    seen = set()
    out = []
    for x in required:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def _has_date_like(text: str) -> bool:
    return bool(re.search(r"\b\d{4}-\d{2}-\d{2}\b", text or ""))


def _has_ids_for_scenario(text: str) -> bool:
    t = (text or "").lower()
    return bool(re.search(r"\bp(?:_gen)?_\d+\b", t)) and bool(re.search(r"\brfp_\d+\b", t))


def _render_table(rows: Any, title: str = "", height: int = 420) -> None:
    if title:
        st.markdown(f"### {title}")
    if not rows:
        st.info("No results.")
        return
    if isinstance(rows, dict):
        # try to show dict as table if it has "results"
        rows = rows.get("results") or rows.get("items") or rows.get("rows") or []
    st.dataframe(rows, use_container_width=True, height=height)


def _render_graphrag(intent: str, out: Dict[str, Any], show_debug: bool) -> None:
    """
    Pretty GraphRAG output renderer.
    Does NOT change business logic, only UI formatting.
    """
    if out.get("error"):
        st.error(out["error"])
        if show_debug:
            st.markdown("### Raw output")
            st.code(_pretty(out), language="json")
        return

    res = out.get("result")

    # Friendly summary box (when available)
    st.markdown("### Summary")
    if intent == "counting":
        # Try a few common shapes
        value = None
        if isinstance(res, dict):
            for k in ["count", "value", "result", "total"]:
                if k in res and isinstance(res[k], (int, float)):
                    value = res[k]
                    break
        if value is None and isinstance(res, (int, float)):
            value = res

        if value is not None:
            st.metric("Count", f"{value}")
        else:
            st.info("Counting result returned, but could not extract a single numeric field to display as a metric.")
            st.code(_pretty(res), language="json")

    elif intent in {"filtering", "temporal"}:
        # show filters if present
        if isinstance(res, dict) and res.get("filters"):
            with st.expander("Applied filters", expanded=False):
                st.code(_pretty(res["filters"]), language="json")

        # results table
        rows = res.get("results") if isinstance(res, dict) else None
        _render_table(rows, title="Results")

        # lightweight footer
        if isinstance(res, dict) and "count" in res:
            st.caption(f"Returned: {res.get('count')}")

    elif intent == "aggregation":
        # Many aggregations: either rows or a dict of metrics.
        if isinstance(res, dict):
            if "results" in res and isinstance(res["results"], list):
                _render_table(res["results"], title="Aggregation results")
            elif "items" in res and isinstance(res["items"], list):
                _render_table(res["items"], title="Aggregation results")
            else:
                # Try render key->value as a small table
                kv = [{"key": k, "value": v} for k, v in res.items()]
                _render_table(kv, title="Aggregation output")
        else:
            st.code(_pretty(res), language="json")

    elif intent == "reasoning":
        # Often returns candidates / matches + explanation
        if isinstance(res, dict):
            # candidates list
            candidates = (
                res.get("candidates")
                or res.get("matches")
                or res.get("results")
                or res.get("people")
                or res.get("suggestions")
            )
            explanation = res.get("explanation") or res.get("notes") or res.get("reasoning")

            if explanation:
                with st.expander("Explanation", expanded=True):
                    st.write(explanation)

            if isinstance(candidates, list):
                _render_table(candidates, title="Candidates / matches")
            else:
                st.code(_pretty(res), language="json")
        else:
            st.code(_pretty(res), language="json")

    elif intent == "scenario":
        # Nice layout: input + before/after + backfill + risks
        if not isinstance(res, dict):
            st.code(_pretty(res), language="json")
        else:
            st.markdown("### Scenario input")
            st.code(_pretty(res.get("input") or {}), language="json")

            col1, col2 = st.columns(2)
            with col1:
                st.markdown("### Person before")
                st.code(_pretty(res.get("person_before") or {}), language="json")
            with col2:
                st.markdown("### Person after")
                st.code(_pretty(res.get("person_after") or {}), language="json")

            # Backfill suggestions (table)
            backfill = res.get("backfill_suggestions") or []
            _render_table(backfill, title="Backfill suggestions", height=340)

            risks = res.get("risks") or []
            if risks:
                st.markdown("### Risks")
                st.dataframe(risks, use_container_width=True, height=220)
            else:
                st.caption("No risks detected.")

            if res.get("project_impact") is not None:
                with st.expander("Project impact", expanded=False):
                    st.code(_pretty(res.get("project_impact")), language="json")

            if res.get("rfp_required_skills") is not None:
                with st.expander("RFP required skills", expanded=False):
                    st.write(res.get("rfp_required_skills"))

    else:
        # fallback
        st.code(_pretty(res), language="json")

    # Raw output toggle at the end
    if show_debug:
        st.markdown("### Raw output")
        st.code(_pretty(out), language="json")


# ---------------------------
# Cached resources
# ---------------------------

@st.cache_resource
def _get_neo() -> Neo4jClient:
    cfg = Neo4jConfig.from_env()
    neo = Neo4jClient(cfg)
    if not neo.ping():
        raise RuntimeError("Neo4j ping failed. Check env vars/connection.")
    return neo


@st.cache_data
def _get_suite_cases(suite_path_str: str) -> List[Tuple[str, str]]:
    return _load_suite_questions(Path(suite_path_str))


# ---------------------------
# UI
# ---------------------------

st.set_page_config(page_title="TalentMatch – GraphRAG vs RAG", layout="wide")
st.title("TalentMatch – GraphRAG vs Baseline RAG")

with st.sidebar:
    st.header("Settings")
    mode = st.selectbox(
        "Mode",
        ["Auto", "GraphRAG (Neo4j)", "Baseline RAG (Vector)"],
        index=0,
        help="Auto = GraphRAG for BI intents; Baseline RAG is vector retrieval + LLM.",
    )

    suite_path = st.text_input("Suite YAML", value="eval/bi_queries_big.yaml")
    dataset_dir = st.text_input(
        "Fixtures dir (optional)",
        value="data/fixtures/generated",
        help="Used only to pin assignments doc for baseline vector RAG.",
    )

    index_dir = st.text_input("Baseline index dir", value="data/rag_index")
    top_k = st.slider("top_k (baseline vector)", 1, 30, 10)

    show_debug = st.checkbox("Show debug / raw outputs", value=False)

st.caption("Tip: pick an example question from your suite, or click a quick example button below.")

# Examples from suite
cases = _get_suite_cases(suite_path)
example_map = {f"{cid} — {q[:80]}": q for cid, q in cases}
if example_map:
    selected = st.selectbox("Examples (from suite)", ["—"] + list(example_map.keys()), index=0)
    if selected != "—":
        st.session_state["question"] = example_map[selected]

# Quick examples (clickable buttons)
st.markdown("### Quick examples")
quick_examples = [
    "pokaż kto ma skill kubernetes",
    "ile osób ma skill python",
    "jakie są top 5 skills w firmie",
    "pokaż kto ma skill aws i jest dostępny między 2025-03-01 a 2025-04-01",
    "dopasuj ludzi do rfp_001",
    "scenario person p_gen_009 rfp rfp_001",
]
cols = st.columns(3)
for i, q in enumerate(quick_examples):
    if cols[i % 3].button(q, use_container_width=True):
        st.session_state["question"] = q
        st.rerun()

question = st.text_area(
    "Your question",
    key="question",
    height=120,
    placeholder="Ask a BI question...",
)

# Intent preview + contextual hints (UX only)
preview_intent = route_query(question) if question.strip() else ""
if preview_intent:
    st.caption(f"Intent preview: {preview_intent}")

    if preview_intent == "scenario" and not _has_ids_for_scenario(question):
        st.info("Scenario queries require explicit IDs. Example: `scenario person p_gen_009 rfp rfp_001`")

    if preview_intent == "temporal" and not _has_date_like(question):
        st.info("Temporal queries work best with explicit date window. Example: `... między 2025-03-01 a 2025-04-01`")

col_run, col_clear = st.columns([1, 1])
with col_run:
    run = st.button("Run", type="primary", use_container_width=True)
with col_clear:
    if st.button("Clear", use_container_width=True):
        st.session_state["question"] = ""
        st.rerun()

if run:
    if not question.strip():
        st.warning("Please enter a question.")
        st.stop()

    # Decide mode
    intent = route_query(question)
    effective_mode = mode
    if mode == "Auto":
        # Auto: treat your known BI intents as GraphRAG, otherwise baseline vector
        if intent in {"counting", "filtering", "aggregation", "temporal", "reasoning", "scenario"}:
            effective_mode = "GraphRAG (Neo4j)"
        else:
            effective_mode = "Baseline RAG (Vector)"

    st.subheader("Result")
    st.write(f"**Intent:** `{intent}` | **Mode:** `{effective_mode}`")

    if effective_mode == "GraphRAG (Neo4j)":
        neo = _get_neo()
        t0 = time.perf_counter()
        out = handle_query(neo, question)  # uses your router+handlers in chat_cli.py
        dt = (time.perf_counter() - t0) * 1000
        st.success(f"Done in {dt:.1f} ms")

        # Pretty GraphRAG UI
        _render_graphrag(intent, out, show_debug)

    else:
        # Baseline vector RAG
        required_doc_ids = _extract_required_doc_ids_from_text(question, dataset_dir)
        t0 = time.perf_counter()
        rag_out = rag_answer(
            question,
            index_dir=Path(index_dir),
            top_k=int(top_k),
            required_doc_ids=required_doc_ids,
        )
        dt = (time.perf_counter() - t0) * 1000

        if isinstance(rag_out, dict) and rag_out.get("error"):
            st.error(f"RAG error: {rag_out.get('error')}")
        else:
            st.success(f"Done in {dt:.1f} ms")

        # Main answer
        answer_text = ""
        if isinstance(rag_out, dict):
            answer_text = rag_out.get("answer") or rag_out.get("response") or rag_out.get("text") or ""
        if answer_text:
            st.markdown("### Answer")
            st.write(answer_text)

        # Sources / hits
        hits = []
        if isinstance(rag_out, dict):
            hits = rag_out.get("hits") or rag_out.get("contexts") or rag_out.get("sources") or []
        st.markdown("### Retrieved context (trimmed)")
        st.code(_pretty(_trim_hits(hits, k=8, chars=800)), language="json")

        if show_debug:
            st.markdown("### Raw output")
            st.code(_pretty(rag_out), language="json")

    st.divider()
    st.markdown("### Notes for demo")
    st.write(
        "- GraphRAG uses Neo4j handlers (counting/filtering/aggregation/temporal/reasoning/scenario).\n"
        "- Baseline RAG uses vector retrieval and an LLM response.\n"
        "- In baseline mode we best-effort pin docs (p_### / rfp_### / assignments) to reduce hallucinations."
    )
