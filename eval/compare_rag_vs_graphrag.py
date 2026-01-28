'''
Porównanie GraphRag vs Naive na podstawie danych testowych ze znanym wynikiem.
Wykorzystujemy też LLM-as-judge (w zasadzie dla zabawy), żeby stwierdził, czy
wynik jest wystarczająco dobry.
'''

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional, DefaultDict
from collections import defaultdict

import yaml
from dotenv import load_dotenv
from openai import AzureOpenAI

from src.graph.neo4j_client import Neo4jClient, Neo4jConfig

from src.engine.handlers.counting import CountingParams, count_available_people
from src.engine.handlers.temporal import TemporalParams, find_available_people
from src.engine.handlers.filtering import FilteringParams, filter_people
from src.engine.handlers.aggregation import (
    AggregationAParams,
    AggregationBParams,
    aggregate_rates_by_seniority,
    top_skills_by_people_count,
)
from src.engine.handlers.reasoning import ReasoningParams, match_people_to_rfp
from src.engine.handlers.scenario import ScenarioParams, simulate_move_to_rfp

from src.baseline_rag.answer import rag_answer
load_dotenv()

_JSON_OBJ_RE = re.compile(r"\{.*\}", re.DOTALL)


# -------------------------
# Small helpers
# -------------------------

from pathlib import Path
from typing import Any, Dict

from src.graph.neo4j_client import Neo4jClient, Neo4jConfig

# Twoje deterministyczne query-engines:
def _baseline_structured_answer(case: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deterministyczny baseline dla counting/filtering/temporal (+ aggregation_A/B).
    Zwraca format podobny do rag_out: {"answer": "...", "hits": [], "error": None, "usage": None}
    """
    ctype = case["type"]
    params = (case.get("graphrag", {}) or {}).get("params", {}) or {}

    cfg = Neo4jConfig.from_env()
    with Neo4jClient(cfg) as neo:
        if ctype == "counting":
            res = count_available_people(
                neo,
                CountingParams(
                    skill=params.get("skill"),
                    seniority=params.get("seniority"),
                    start_date=params.get("start_date"),
                    end_date=params.get("end_date"),
                    min_free_fte=float(params.get("min_free_fte", 0.5)),
                ),
            )
            ids = res.get("person_ids", [])
            answer = (
                f"Odpowiedź: {res.get('count', 0)} osób.\n"
                f"Person IDs: {', '.join(ids)}"
            )
            return {"answer": answer, "hits": [], "error": None, "usage": None}

        if ctype == "filtering":
            res = filter_people(
                neo,
                FilteringParams(
                    seniority=params.get("seniority"),
                    location=params.get("location"),
                    max_rate=params.get("max_rate"),
                    skills=params.get("skills"),
                    skills_mode=params.get("skills_mode", "any"),
                    start_date=params.get("start_date"),
                    end_date=params.get("end_date"),
                    min_free_fte=float(params.get("min_free_fte", 0.0)),
                    limit=int(params.get("limit", 50)),
                    include_debug=True,
                ),
            )
            rows = res.get("results", [])
            ids = [r.get("person_id") for r in rows if r.get("person_id")]
            answer_lines = ["Oto osoby spełniające warunki:", *[f"- {pid}" for pid in ids]]
            return {"answer": "\n".join(answer_lines), "hits": [], "error": None, "usage": None}

        if ctype == "temporal":
            res = find_available_people(
                neo,
                TemporalParams(
                    start_date=params["start_date"],
                    end_date=params["end_date"],
                    min_free_fte=float(params.get("min_free_fte", 0.5)),
                    skill=params.get("skill"),
                    seniority=params.get("seniority"),
                    location=params.get("location"),
                    max_rate=params.get("max_rate"),
                    limit=int(params.get("limit", 50)),
                    include_debug=True,
                ),
            )
            rows = res.get("results", [])
            ids = [r.get("person_id") for r in rows if r.get("person_id")]
            answer = (
                f"Oto osoby z free_fte >= {params.get('min_free_fte', 0.5)} "
                f"w oknie {params['start_date']}..{params['end_date']}:\n"
                + "\n".join(f"- {pid}" for pid in ids)
            )
            return {"answer": answer, "hits": [], "error": None, "usage": None}

        # PATCH: structured baseline for aggregations
        if ctype == "aggregation_A":
            res = aggregate_rates_by_seniority(neo, AggregationAParams(**params))
            rows = res.get("rows", []) or []
            lines = ["Rates by seniority (avg_rate):"]
            for r in rows:
                if not isinstance(r, dict):
                    continue
                seniority = r.get("seniority")
                avg_rate = r.get("avg_rate")
                people_count = r.get("people_count", r.get("count"))
                lines.append(f"- {seniority}: avg_rate={avg_rate} people_count={people_count}")
            return {"answer": "\n".join(lines), "hits": [], "error": None, "usage": None}

        if ctype == "aggregation_B":
            res = top_skills_by_people_count(neo, AggregationBParams(**params))
            rows = res.get("rows", []) or []
            lines = ["Top skills by people_count:"]
            for r in rows:
                if not isinstance(r, dict):
                    continue
                skill = r.get("skill")
                people_count = r.get("people_count")
                lines.append(f"- {skill}: {people_count}")
            return {"answer": "\n".join(lines), "hits": [], "error": None, "usage": None}

    raise ValueError(f"Unsupported structured baseline type: {ctype}")


def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _clip(s: Any, n: int) -> str:
    s = "" if s is None else str(s)
    if len(s) <= n:
        return s
    return s[:n] + "…"


def _extract_person_ids_from_results(results: Any) -> List[str]:
    if isinstance(results, dict) and "results" in results and isinstance(results["results"], list):
        out = []
        for r in results["results"]:
            if isinstance(r, dict) and r.get("person_id"):
                out.append(r["person_id"])
        return out
    return []


def _results_len(out: Dict[str, Any]) -> int:
    if isinstance(out, dict) and "results" in out and isinstance(out["results"], list):
        return len(out["results"])
    return 0


def _assert_equal_unordered(actual: List[str], expected: List[str]) -> Tuple[bool, str]:
    a = sorted(actual)
    e = sorted(expected)
    if a != e:
        return False, f"Expected IDs {e}, got {a}"
    return True, "ok"


def _assert_contains_rows(rows: List[Dict[str, Any]], expected_list: List[Dict[str, Any]]) -> Tuple[bool, str]:
    for exp in expected_list:
        found = False
        for r in rows:
            ok = True
            for k, v in exp.items():
                if r.get(k) != v:
                    ok = False
                    break
            if ok:
                found = True
                break
        if not found:
            return False, f"Missing expected row subset: {exp}"
    return True, "ok"


def _assert_contains_skills(rows: List[Dict[str, Any]], expected_skills: List[Dict[str, Any]]) -> Tuple[bool, str]:
    idx = {(r.get("skill"), r.get("people_count")) for r in rows}
    for exp in expected_skills:
        if (exp.get("skill"), exp.get("people_count")) not in idx:
            return False, f"Missing expected skill tuple: {exp}"
    return True, "ok"


def _person_has_skills(neo: Neo4jClient, person_id: str, skills_norm: List[str]) -> bool:
    q = """
    MATCH (p:Person {person_id:$pid})-[:HAS_SKILL]->(s:Skill)
    RETURN collect(s.name_norm) AS skills
    """
    rows = neo.execute(q, {"pid": person_id}, readonly=True)
    got = set(rows[0]["skills"] if rows else [])
    return all(s in got for s in skills_norm)


def _extract_json_object(text: str) -> Dict[str, Any]:
    text = (text or "").strip()
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass

    m = _JSON_OBJ_RE.search(text)
    if not m:
        raise ValueError("Judge did not return JSON.")
    return json.loads(m.group(0))


# -------------------------
# RAG output normalization (important for judge + reporting)
# -------------------------

def _normalize_rag_out(rag_out: Any) -> Dict[str, Any]:
    """
    Normalize possible rag_answer() outputs into a stable shape:
      {
        "answer": str,
        "hits": [ {"doc_id":..., "source_type":..., "score":..., "text":...}, ... ],
        "usage": dict|None,
        "error": str|None,
        "raw": original
      }
    """
    if not isinstance(rag_out, dict):
        return {"answer": "", "hits": [], "usage": None, "error": "rag_out_not_dict", "raw": rag_out}

    if rag_out.get("error"):
        return {"answer": "", "hits": [], "usage": rag_out.get("usage"), "error": str(rag_out.get("error")), "raw": rag_out}

    answer = (
        rag_out.get("answer")
        or rag_out.get("response")
        or rag_out.get("final")
        or rag_out.get("output")
        or rag_out.get("text")
        or ""
    )

    hits = (
        rag_out.get("hits")
        or rag_out.get("contexts")
        or rag_out.get("context")
        or rag_out.get("documents")
        or rag_out.get("sources")
        or []
    )

    norm_hits: List[Dict[str, Any]] = []
    if isinstance(hits, list):
        for h in hits:
            if isinstance(h, str):
                norm_hits.append({"text": h})
            elif isinstance(h, dict):
                txt = h.get("text") or h.get("content") or h.get("chunk") or ""
                norm_hits.append(
                    {
                        "doc_id": h.get("doc_id") or h.get("id"),
                        "source_type": h.get("source_type") or h.get("type"),
                        "score": h.get("score"),
                        "path": h.get("path"),
                        "text": str(txt),
                    }
                )
            else:
                norm_hits.append({"text": str(h)})
    elif isinstance(hits, str):
        norm_hits.append({"text": hits})

    return {
        "answer": str(answer),
        "hits": norm_hits,
        "usage": rag_out.get("usage"),
        "error": None,
        "raw": rag_out,
    }


def _trim_hits_for_report(hits: List[Dict[str, Any]], max_hits: int, max_text_chars: int) -> List[Dict[str, Any]]:
    out = []
    for h in hits[:max_hits]:
        if not isinstance(h, dict):
            out.append({"text": _clip(h, max_text_chars)})
            continue
        out.append(
            {
                "doc_id": h.get("doc_id"),
                "source_type": h.get("source_type"),
                "score": h.get("score"),
                "path": h.get("path"),
                "text_excerpt": _clip(h.get("text", ""), max_text_chars),
            }
        )
    return out


# -------------------------
# GraphRAG execution
# -------------------------

def run_graphrag_case(neo: Neo4jClient, case: Dict[str, Any]) -> Dict[str, Any]:
    ctype = case["type"]
    params = case["graphrag"]["params"]

    if ctype == "counting":
        return count_available_people(neo, CountingParams(**params))
    if ctype == "temporal":
        return find_available_people(neo, TemporalParams(**params))
    if ctype == "filtering":
        return filter_people(neo, FilteringParams(**params))
    if ctype == "aggregation_A":
        return aggregate_rates_by_seniority(neo, AggregationAParams(**params))
    if ctype == "aggregation_B":
        return top_skills_by_people_count(neo, AggregationBParams(**params))
    if ctype == "reasoning":
        return match_people_to_rfp(neo, ReasoningParams(**params))
    if ctype == "scenario":
        return simulate_move_to_rfp(neo, ScenarioParams(**params))

    raise ValueError(f"Unknown case type: {ctype}")


def assert_expected(neo: Neo4jClient, case: Dict[str, Any], graphrag_out: Dict[str, Any]) -> Tuple[bool, str]:
    exp = case["graphrag"].get("expect", {})
    ctype = case["type"]

    if ctype == "counting":
        if "count" in exp and int(graphrag_out.get("count", -999)) != int(exp["count"]):
            return False, f"Expected count={exp['count']}, got {graphrag_out.get('count')}"
        if "min_count" in exp and int(graphrag_out.get("count", 0)) < int(exp["min_count"]):
            return False, f"Expected count >= {exp['min_count']}, got {graphrag_out.get('count')}"
        if "person_ids_any_order" in exp:
            ok, msg = _assert_equal_unordered(graphrag_out.get("person_ids", []), exp["person_ids_any_order"])
            if not ok:
                return ok, msg
        return True, "ok"

    if ctype in ("temporal", "filtering"):
        if "person_ids_any_order" in exp:
            actual_ids = _extract_person_ids_from_results(graphrag_out)
            return _assert_equal_unordered(actual_ids, exp["person_ids_any_order"])
        if "min_results" in exp:
            n = _results_len(graphrag_out)
            if n < int(exp["min_results"]):
                return False, f"Expected results >= {exp['min_results']}, got {n}"
        return True, "ok"

    if ctype == "aggregation_A":
        rows = graphrag_out.get("rows", [])
        if "contains" in exp:
            return _assert_contains_rows(rows, exp["contains"])
        return True, "ok"

    if ctype == "aggregation_B":
        rows = graphrag_out.get("rows", [])
        if "contains_skills" in exp:
            return _assert_contains_skills(rows, exp["contains_skills"])
        if "must_include_skills_any" in exp:
            got = {r.get("skill") for r in rows if r.get("skill")}
            wanted = [str(x).lower() for x in exp["must_include_skills_any"]]
            if not any(w in got for w in wanted):
                return False, f"Expected any of skills {wanted} in rows, got {sorted(got)}"
        return True, "ok"

    if ctype == "reasoning":
        if "top1_person_id" in exp:
            res = graphrag_out.get("results", [])
            top1 = res[0]["person_id"] if res else None
            if top1 != exp["top1_person_id"]:
                return False, f"Expected top1={exp['top1_person_id']}, got {top1}"
        if "top1_must_have_skills_all" in exp:
            res = graphrag_out.get("results", [])
            top1 = res[0]["person_id"] if res else None
            if not top1:
                return False, "No top1 result"
            needed = [str(s).lower() for s in exp["top1_must_have_skills_all"]]
            if not _person_has_skills(neo, top1, needed):
                return False, f"Top1={top1} does not have required skills {needed}"
        return True, "ok"

    if ctype == "scenario":
        if "person_after_free_fte" in exp:
            free_after = graphrag_out.get("person_after", {}).get("free_fte")
            if free_after is None:
                return False, "Missing person_after.free_fte"
            if abs(float(free_after) - float(exp["person_after_free_fte"])) > 1e-6:
                return False, f"Expected person_after.free_fte={exp['person_after_free_fte']}, got {free_after}"
        if "person_after_free_fte_at_most" in exp:
            free_after = graphrag_out.get("person_after", {}).get("free_fte")
            if free_after is None:
                return False, "Missing person_after.free_fte"
            if float(free_after) > float(exp["person_after_free_fte_at_most"]) + 1e-6:
                return False, f"Expected free_fte <= {exp['person_after_free_fte_at_most']}, got {free_after}"
        return True, "ok"

    return True, "ok"


# -------------------------
# LLM-as-judge
# -------------------------

def _make_judge_client() -> AzureOpenAI:
    endpoint = os.environ["AZURE_OPENAI_ENDPOINT"]
    api_key = os.environ["AZURE_OPENAI_API_KEY"]
    api_version = os.environ.get("AZURE_OPENAI_API_VERSION")
    return AzureOpenAI(api_key=api_key, api_version=api_version, azure_endpoint=endpoint)


JUDGE_SYSTEM = """You are an impartial evaluator of QA system outputs.
You will be given:
- a user question
- a ground-truth answer in structured JSON produced by a deterministic graph system
- a baseline RAG answer (free text) and its retrieved context snippets

Decide whether the baseline RAG answer is correct ENOUGH compared to the ground-truth.
Be strict about numbers, dates, counts, and constraints (availability/FTE, filters).
If the RAG answer is vague, hand-wavy, or does not commit to the correct value(s), mark it FAIL.

Return ONLY JSON in this schema:
{
  "verdict": "pass" | "fail",
  "score": number,         // 0.0..1.0
  "reason": string,
  "missing": string|null
}
No markdown. No extra text.
"""


def judge_rag_answer(
    *,
    client: AzureOpenAI,
    deployment: str,
    case: Dict[str, Any],
    graphrag_out: Dict[str, Any],
    rag_norm: Dict[str, Any],
    judge_context_k: int,
    judge_context_chars: int,
) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """
    Returns (judge_result, judge_usage)
    """
    question = case.get("question", "")
    ctype = case.get("type", "")

    rag_answer_text = _clip(rag_norm.get("answer", ""), 6000)
    rag_hits = rag_norm.get("hits") or []

    # compact GT (keeps tokens low)
    gt_compact: Dict[str, Any] = {"type": ctype}
    if ctype == "counting":
        gt_compact.update({"count": graphrag_out.get("count"), "person_ids": graphrag_out.get("person_ids")})
    elif ctype in ("filtering", "temporal"):
        gt_compact.update({"person_ids": _extract_person_ids_from_results(graphrag_out)})
    elif ctype in ("aggregation_A", "aggregation_B"):
        gt_compact.update({"rows": graphrag_out.get("rows", [])[:20]})
    elif ctype == "reasoning":
        gt_compact.update({"results": graphrag_out.get("results", [])[:5]})
    elif ctype == "scenario":
        gt_compact.update(
            {
                "person_before": graphrag_out.get("person_before"),
                "person_after": graphrag_out.get("person_after"),
                "notes": graphrag_out.get("notes"),
            }
        )
    else:
        gt_compact.update({"raw": graphrag_out})

    context_parts = []
    for i, h in enumerate(rag_hits[:judge_context_k]):
        if isinstance(h, dict):
            txt = _clip(h.get("text", ""), judge_context_chars)
        else:
            txt = _clip(h, judge_context_chars)
        context_parts.append(f"[{i+1}] {txt}")
    context = "\n\n".join(context_parts)

    user = f"""QUESTION:
{question}

TASK_TYPE:
{ctype}

GROUND_TRUTH_JSON:
{json.dumps(gt_compact, ensure_ascii=False)}

BASELINE_RAG_ANSWER:
{rag_answer_text}

BASELINE_RAG_RETRIEVED_CONTEXT:
{context}
"""

    resp = client.chat.completions.create(
        model=deployment,
        messages=[
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": user},
        ],
    )

    content = resp.choices[0].message.content or ""
    out = _extract_json_object(content)

    verdict = str(out.get("verdict", "")).lower()
    if verdict not in {"pass", "fail"}:
        verdict = "fail"

    try:
        score = float(out.get("score", 0.0))
    except Exception:
        score = 0.0
    score = max(0.0, min(1.0, score))

    judge_usage = getattr(resp, "usage", None)
    if judge_usage is not None:
        judge_usage = {
            "prompt_tokens": getattr(judge_usage, "prompt_tokens", None),
            "completion_tokens": getattr(judge_usage, "completion_tokens", None),
            "total_tokens": getattr(judge_usage, "total_tokens", None),
        }

    return (
        {
            "verdict": verdict,
            "score": score,
            "reason": out.get("reason", ""),
            "missing": out.get("missing", None),
        },
        judge_usage,
    )


# -------------------------
# Retrieval diagnostics
# -------------------------

def _diagnose_retrieval(case: Dict[str, Any], rag_norm: Dict[str, Any]) -> Dict[str, Any]:
    hits = rag_norm.get("hits") or []
    hit_doc_ids = []
    hit_source_types = []
    for h in hits:
        if isinstance(h, dict):
            if h.get("doc_id"):
                hit_doc_ids.append(h.get("doc_id"))
            if h.get("source_type"):
                hit_source_types.append(h.get("source_type"))

    params = (case.get("graphrag", {}) or {}).get("params", {}) or {}
    person_id_target = params.get("person_id") or params.get("candidate_person_id")
    rfp_id_target = params.get("rfp_id")

    contains_person = bool(person_id_target) and (person_id_target in set(hit_doc_ids))
    contains_rfp = bool(rfp_id_target) and (rfp_id_target in set(hit_doc_ids))

    return {
        "hit_doc_ids": hit_doc_ids[:50],
        "hit_source_types": sorted(set([x for x in hit_source_types if x])),
        "target_person_id": person_id_target,
        "target_rfp_id": rfp_id_target,
        "contains_target_person": contains_person,
        "contains_target_rfp": contains_rfp,
    }


def _pick_assignments_doc_id_from_dataset(dataset: str) -> str:
    ds = (dataset or "").strip()
    if ds:
        p = Path(ds)
        if p.exists() and p.is_dir():
            cand = [
                p / "assignments_gen_001.json",
                p / "assignments_001.json",
            ]
            for c in cand:
                if c.exists():
                    return c.stem

            any_files = sorted(p.rglob("assignments_*.json"))
            if any_files:
                return any_files[0].stem

    return "assignments_gen_001" if "gen" in ds.lower() else "assignments_001"


# -------------------------
# Main
# -------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="eval/bi_queries.yaml", help="Path to YAML suite file")
    ap.add_argument("--index-dir", default="data/rag_index", help="Baseline RAG index directory")

    ap.add_argument("--top-k", type=int, default=5, help="Top-k passages for baseline RAG retrieval")
    ap.add_argument("--judge", action="store_true", help="Enable LLM-as-judge for baseline RAG")
    ap.add_argument("--judge-threshold", type=float, default=0.7, help="Score threshold for RAG PASS (0..1)")
    ap.add_argument("--judge-max-cases", type=int, default=9999, help="Limit judged cases (cost control)")

    ap.add_argument("--judge-context-k", type=int, default=0, help="How many hits to include in judge prompt (0 = use effective_top_k)")
    ap.add_argument("--judge-context-chars", type=int, default=700, help="Chars per hit in judge prompt")

    ap.add_argument("--report-max-hits", type=int, default=10, help="How many hits to save in report (trimmed)")
    ap.add_argument("--report-hit-chars", type=int, default=500, help="Chars per hit saved in report")

    args = ap.parse_args()

    yaml_path = Path(args.suite)
    if not yaml_path.exists():
        raise FileNotFoundError(f"Missing suite file: {yaml_path}")

    with yaml_path.open("r", encoding="utf-8") as f:
        suite = yaml.safe_load(f)

    cases: List[Dict[str, Any]] = suite.get("cases", [])
    if not cases:
        raise ValueError("No cases found in YAML")

    suite_defaults = suite.get("defaults", {}) or {}

    report_dir = Path("eval/reports")
    _ensure_dir(report_dir)

    cfg = Neo4jConfig.from_env()
    with Neo4jClient(cfg) as neo:
        if not neo.ping():
            raise RuntimeError("Neo4j ping failed. Check env vars/connection.")
        print("Neo4j connected ✅")

        judge_client: Optional[AzureOpenAI] = None
        judge_deployment = os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT")
        if args.judge:
            if not judge_deployment:
                raise RuntimeError("Missing AZURE_OPENAI_CHAT_DEPLOYMENT for judge.")
            judge_client = _make_judge_client()
            print(
                f"LLM judge enabled ✅ (threshold={args.judge_threshold}, deployment={judge_deployment})"
            )

        results: List[Dict[str, Any]] = []

        graphrag_passed = 0

        rag_judge_passed = 0
        rag_judge_total = 0

        breakdown: DefaultDict[str, Dict[str, int]] = defaultdict(lambda: {"cases": 0, "graph_pass": 0, "rag_pass": 0})
        rag_tokens_total = 0
        rag_tokens_n = 0
        judge_tokens_total = 0
        judge_tokens_n = 0

        # PATCH: count baseline modes
        baseline_mode_counts: Dict[str, int] = {"structured_tools": 0, "vector_rag": 0}

        for idx, case in enumerate(cases, start=1):
            cid = case["id"]
            ctype = case["type"]
            q = case.get("question", "")
            breakdown[ctype]["cases"] += 1

            print(f"- Running {cid} ({ctype})")

            try:
                graphrag_out = run_graphrag_case(neo, case)
                ok, msg = assert_expected(neo, case, graphrag_out)
            except Exception as e:
                graphrag_out = {"error": str(e)}
                ok, msg = False, f"exception: {e}"

            if ok:
                graphrag_passed += 1
                breakdown[ctype]["graph_pass"] += 1

            effective_top_k = int(args.top_k)
            if suite_defaults.get("top_k") is not None:
                effective_top_k = int(suite_defaults["top_k"])
            if case.get("top_k") is not None:
                effective_top_k = int(case["top_k"])

            params = (case.get("graphrag", {}) or {}).get("params", {}) or {}
            person_id_target = params.get("person_id") or params.get("candidate_person_id")
            rfp_id_target = params.get("rfp_id")

            required_doc_ids: List[str] = []
            if isinstance(person_id_target, str) and person_id_target:
                required_doc_ids.append(person_id_target)
            if isinstance(rfp_id_target, str) and rfp_id_target:
                required_doc_ids.append(rfp_id_target)

            dataset = str(suite.get("dataset") or "")
            assignments_doc_id = _pick_assignments_doc_id_from_dataset(dataset)
            if ctype in {"counting", "temporal", "scenario"} or ("fte" in q.lower()) or ("dostęp" in q.lower()):
                required_doc_ids.append(assignments_doc_id)

            _seen = set()
            required_doc_ids = [x for x in required_doc_ids if not (x in _seen or _seen.add(x))]

            # PATCH: structured baseline also for aggregation_A/B
            baseline_mode = "structured_tools" if case["type"] in {"counting", "filtering", "temporal", "aggregation_A", "aggregation_B"} else "vector_rag"
            baseline_mode_counts[baseline_mode] = baseline_mode_counts.get(baseline_mode, 0) + 1

            try:
                if baseline_mode == "structured_tools":
                    rag_out_raw = _baseline_structured_answer(case)
                else:
                    rag_out_raw = rag_answer(
                        q,
                        index_dir=Path(args.index_dir),
                        top_k=effective_top_k,
                        required_doc_ids=required_doc_ids,
                    )
            except Exception as e:
                rag_out_raw = {"error": str(e)}

            rag_norm = _normalize_rag_out(rag_out_raw)

            usage = rag_norm.get("usage") if isinstance(rag_norm, dict) else None
            if isinstance(usage, dict):
                total = usage.get("total_tokens")
                if isinstance(total, int):
                    rag_tokens_total += total
                    rag_tokens_n += 1

            retrieval_diag = _diagnose_retrieval(case, rag_norm)

            rag_judge = None
            rag_judge_ok = None
            judge_usage = None

            if judge_client is not None and idx <= args.judge_max_cases:
                try:
                    context_k = args.judge_context_k if args.judge_context_k > 0 else effective_top_k
                    rag_judge, judge_usage = judge_rag_answer(
                        client=judge_client,
                        deployment=judge_deployment,  # type: ignore[arg-type]
                        case=case,
                        graphrag_out=graphrag_out,
                        rag_norm=rag_norm,
                        judge_context_k=context_k,
                        judge_context_chars=args.judge_context_chars,
                    )

                    rag_judge_total += 1

                    score = float(rag_judge.get("score", 0.0) or 0.0)
                    rag_judge_ok = score >= float(args.judge_threshold)

                    if rag_judge_ok:
                        rag_judge_passed += 1
                        breakdown[ctype]["rag_pass"] += 1

                    if isinstance(judge_usage, dict):
                        tt = judge_usage.get("total_tokens")
                        if isinstance(tt, int):
                            judge_tokens_total += tt
                            judge_tokens_n += 1

                except Exception as e:
                    rag_judge = {"verdict": "fail", "score": 0.0, "reason": f"judge exception: {e}", "missing": None}
                    rag_judge_total += 1
                    rag_judge_ok = False

            rag_hits_trimmed = _trim_hits_for_report(
                rag_norm.get("hits") or [],
                max_hits=int(args.report_max_hits),
                max_text_chars=int(args.report_hit_chars),
            )

            results.append(
                {
                    "id": cid,
                    "type": ctype,
                    "question": q,
                    "effective_top_k": effective_top_k,
                    "baseline_mode": baseline_mode,
                    "graphrag_ok": ok,
                    "graphrag_msg": msg,
                    "graphrag_out": graphrag_out,
                    "rag_out": {
                        "answer": rag_norm.get("answer"),
                        "hits": rag_hits_trimmed,
                        "error": rag_norm.get("error"),
                        "usage": rag_norm.get("usage"),
                    },
                    "retrieval": retrieval_diag,
                    "rag_judge": rag_judge,
                    "rag_judge_ok": rag_judge_ok,
                    "judge_usage": judge_usage,
                }
            )

        breakdown_by_type = dict(breakdown)

        summary = {
            "suite": {
                "path": str(yaml_path),
                "version": suite.get("version"),
                "dataset": suite.get("dataset"),
                "cases": len(results),
                "defaults": suite_defaults,
            },
            "graphrag_passed": graphrag_passed,
            "graphrag_failed": len(results) - graphrag_passed,
            "graphrag_pass_rate": round(graphrag_passed / max(len(results), 1), 4),

            "rag_judge_enabled": bool(args.judge),
            "rag_judge_threshold": args.judge_threshold if args.judge else None,
            "rag_judge_cases": rag_judge_total if args.judge else 0,
            "rag_judge_passed": rag_judge_passed if args.judge else 0,
            "rag_judge_pass_rate": round(rag_judge_passed / max(rag_judge_total, 1), 4) if args.judge else None,

            "breakdown_by_type": breakdown_by_type,

            # PATCH: new summary field
            "baseline_mode_counts": baseline_mode_counts,

            "token_stats": {
                "rag_avg_total_tokens": round(rag_tokens_total / rag_tokens_n, 2) if rag_tokens_n else None,
                "judge_avg_total_tokens": round(judge_tokens_total / judge_tokens_n, 2) if judge_tokens_n else None,
                "rag_samples_with_usage": rag_tokens_n,
                "judge_samples_with_usage": judge_tokens_n,
            },

            "env": {
                "azure_chat_deployment": os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT"),
                "azure_embedding_deployment": os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT"),
            },
            "results": results,
        }

        report_name = f"report_{yaml_path.stem}.json"
        out_path = report_dir / report_name
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)

        print("\nDone ✅")
        print(f"GraphRAG pass rate: {summary['graphrag_pass_rate']*100:.1f}%")
        if args.judge:
            print(f"RAG (LLM-judge) pass rate: {summary['rag_judge_pass_rate']*100:.1f}%")
        print(f"Report written to: {out_path}")


if __name__ == "__main__":
    main()
