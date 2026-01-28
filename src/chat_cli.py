from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.graph.neo4j_client import Neo4jClient, Neo4jConfig

from src.engine.handlers.counting import CountingParams, count_available_people
from src.engine.handlers.filtering import FilteringParams, filter_people
from src.engine.handlers.temporal import TemporalParams, find_available_people
from src.engine.handlers.aggregation import (
    AggregationAParams,
    AggregationBParams,
    aggregate_rates_by_seniority,
    top_skills_by_people_count,
)
from src.engine.handlers.reasoning import ReasoningParams, match_people_to_rfp
from src.engine.handlers.scenario import ScenarioParams, simulate_move_to_rfp
from dotenv import load_dotenv
load_dotenv()

# -----------------------------
# Parsing helpers
# -----------------------------

DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
FTE_RE = re.compile(r"\b(0(\.\d+)?|1(\.0+)?)\b")
RATE_RE = re.compile(r"(?:<=|max|do)\s*(\d{2,4})(?:\s*€|eur|euro|/h|h)?", re.IGNORECASE)

PERSON_ID_RE = re.compile(r"\b(p_\d+)\b", re.IGNORECASE)
RFP_ID_RE = re.compile(r"\b(rfp_\d+)\b", re.IGNORECASE)
PROJECT_ID_RE = re.compile(r"\b(proj_\d+)\b", re.IGNORECASE)

SENIORITY_WORDS = {"junior", "mid", "senior", "staff", "principal"}
LOCATION_WORDS = {"pl", "de", "remote", "eu"}


def _pretty(payload: Dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _extract_dates(text: str) -> List[str]:
    return DATE_RE.findall(text)

def _extract_ids_for_scenario(text: str):
    pid = None
    rid = None

    m = re.search(r"\b(p(?:_gen)?_\d+)\b", text, re.IGNORECASE)
    if m:
        pid = m.group(1)

    m = re.search(r"\b(rfp_\d+)\b", text, re.IGNORECASE)
    if m:
        rid = m.group(1)

    return pid, rid

def _extract_first_float(text: str) -> Optional[float]:
    m = FTE_RE.search(text)
    if not m:
        return None
    try:
        return float(m.group(0))
    except Exception:
        return None


def _extract_max_rate(text: str) -> Optional[float]:
    m = RATE_RE.search(text)
    if not m:
        return None
    try:
        return float(m.group(1))
    except Exception:
        return None


def _extract_ids(text: str) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    person = PERSON_ID_RE.search(text)
    rfp = RFP_ID_RE.search(text)
    proj = PROJECT_ID_RE.search(text)
    return (
        person.group(1).lower() if person else None,
        rfp.group(1).lower() if rfp else None,
        proj.group(1).lower() if proj else None,
    )


def _extract_seniority(text: str) -> Optional[str]:
    words = set(re.findall(r"[a-zA-Z]+", text.lower()))
    for s in SENIORITY_WORDS:
        if s in words:
            return s
    return None


def _extract_location(text: str) -> Optional[str]:
    words = set(re.findall(r"[a-zA-Z]+", text.lower()))
    # only return if explicitly present
    for loc in LOCATION_WORDS:
        if loc in words:
            # normalize
            if loc in {"pl", "de"}:
                return loc.upper()
            return loc
    return None


def _extract_skills(text: str) -> List[str]:
    """
    MVP skill extraction:
    - supports patterns:
        "skill: python, aws"
        "skills: python, aws"
        "skill python aws"
        "skills kubernetes"
        "w skills kubernetes"
    - otherwise tries to capture tech tokens (simple heuristic)
    """
    t = (text or "").strip()

    # 1) Explicit "skill(s) ..." tail, with or without ":" / "="
    m = re.search(r"\bskills?\b\s*(?::|=)?\s*(.+)$", t, re.IGNORECASE)
    if m:
        tail = m.group(1).strip()
        # stop tail at common separators that start other constraints
        tail = re.split(r"\b(max|do|<=|from|to|od|between|w okresie|okres|window)\b", tail, flags=re.IGNORECASE)[0].strip()
        # split by commas or whitespace
        parts = re.split(r"[,\|/]+|\s+", tail)
        skills = [p.strip() for p in parts if p.strip()]
        # drop obvious junk tokens
        junk = {"w", "ze", "z", "ma", "mam", "kto", "pokaż", "pokaz", "lista", "show", "list"}
        skills = [s for s in skills if s.lower() not in junk]
        return skills

    # 2) capture common tech tokens (simple heuristic)
    tokens = re.findall(r"\b[A-Za-z][A-Za-z0-9\.\+\-#]{1,}\b", t)
    stop = {
        "count", "how", "many", "who", "show", "list", "find", "available", "in", "from", "to",
        "between", "and", "or", "with", "senior", "mid", "junior", "rate", "max", "do", "for",
        "rfp", "proj", "person", "move", "scenario", "what", "if", "match", "top", "skills",
        "aggregation", "avg", "average", "by", "per", "window",
        # PL common
        "pokaż", "pokaz", "kto", "ma", "w", "skills", "skill", "znajdź", "znajdz"
    }
    out = []
    for tok in tokens:
        if tok.lower() in stop:
            continue
        # Skip IDs like p_001
        if re.match(r"^(p|rfp|proj)_\d+$", tok.lower()):
            continue
        # accept tech-looking tokens (keep previous behavior)
        if tok.isupper() or (tok[0].isupper() and tok[1:].islower()):
            out.append(tok)

    # dedupe preserve order
    seen = set()
    res = []
    for s in out:
        sl = s.lower()
        if sl in seen:
            continue
        seen.add(sl)
        res.append(s)
    return res

# -----------------------------
# Router
# -----------------------------

def route_query(text: str) -> str:
    t = text.lower().strip()

    # scenario
    if any(k in t for k in ["what-if", "what if", "co jeśli", "scenario", "scenariusz", "move", "przenieś", "przenies", "przesuń", "przesun"]):
        return "scenario"

    # reasoning/matching
    if any(k in t for k in ["match", "dopasuj", "dopasowanie", "ranking", "kogo", "najlepiej", "rfp"]) and "scenario" not in t:
        # if it includes explicit rfp id -> likely reasoning
        if "rfp_" in t or "dopasuj" in t or "match" in t or "ranking" in t:
            return "reasoning"

    # aggregation
    if any(k in t for k in ["avg", "average", "średnia", "srednia", "aggregation", "agregacja", "top skills", "najczęstsze", "najczestsze"]):
        return "aggregation"

    # temporal
    dates = _extract_dates(t)
    if any(k in t for k in ["window", "okres", "w okresie", "between", "od", "do", "from", "to", "next quarter", "kwartał", "kwartal"]):
        if len(dates) >= 2 or "od" in t and "do" in t:
            return "temporal"

    # counting vs filtering
    if any(k in t for k in ["ilu", "ile", "count", "how many"]):
        return "counting"

    if any(k in t for k in ["pokaż", "pokaz", "lista", "show", "list", "find", "znajdź", "znajdz"]):
        return "filtering"

    # fallback
    return "filtering"


# -----------------------------
# Intent execution
# -----------------------------

def handle_query(neo: Neo4jClient, text: str) -> Dict[str, Any]:
    intent = route_query(text)
    dates = _extract_dates(text)
    seniority = _extract_seniority(text)
    location = _extract_location(text)
    max_rate = _extract_max_rate(text)
    skills = _extract_skills(text)

    person_id, rfp_id, project_id = _extract_ids(text)
    fte = _extract_first_float(text)  # used for min_free_fte or allocation depending on intent

    # Default window if user provides 2 dates
    start_date = dates[0] if len(dates) >= 1 else None
    end_date = dates[1] if len(dates) >= 2 else None

    # Dispatch
    if intent == "counting":
        skill = skills[0] if skills else None
        res = count_available_people(
            neo,
            CountingParams(
                skill=skill,
                seniority=seniority,
                start_date=start_date,
                end_date=end_date,
                min_free_fte=float(fte) if fte is not None else 0.5,
            ),
        )
        return {"intent": intent, "query": text, "result": res}

    if intent == "temporal":
        if not (start_date and end_date):
            return {
                "intent": intent,
                "query": text,
                "error": "Temporal queries require two dates in format YYYY-MM-DD (start and end).",
            }
        skill = skills[0] if skills else None
        res = find_available_people(
            neo,
            TemporalParams(
                start_date=start_date,
                end_date=end_date,
                min_free_fte=float(fte) if fte is not None else 0.5,
                skill=skill,
                seniority=seniority,
                location=location,
                max_rate=max_rate,
                limit=50,
                include_debug=True,
            ),
        )
        return {"intent": intent, "query": text, "result": res}

    if intent == "filtering":
        skills_mode = "all" if ("all" in text.lower() or "wszystkie" in text.lower()) else "any"
        res = filter_people(
            neo,
            FilteringParams(
                seniority=seniority,
                location=location,
                max_rate=max_rate,
                skills=skills if skills else None,
                skills_mode = skills_mode,
                start_date=start_date,
                end_date=end_date,
                min_free_fte=float(fte) if (fte is not None and start_date and end_date) else 0.0,
                limit=50,
                include_debug=True,
            ),
        )
        return {"intent": intent, "query": text, "result": res}

    if intent == "aggregation":
        t = text.lower()
        # choose A or B based on keywords
        if "top" in t or "skill" in t or "skills" in t or "najczęstsze" in t or "najczestsze" in t:
            res = top_skills_by_people_count(
                neo,
                AggregationBParams(location=location, seniority=seniority, limit=20),
            )
        else:
            res = aggregate_rates_by_seniority(
                neo,
                AggregationAParams(location=location, seniority=seniority),
            )
        return {"intent": intent, "query": text, "result": res}

    if intent == "reasoning":
        if not rfp_id:
            # allow user to say "rfp rfp_001" or "match for rfp_001"
            return {
                "intent": intent,
                "query": text,
                "error": "Reasoning/matching requires an RFP id like rfp_001 in the query.",
            }
        res = match_people_to_rfp(
            neo,
            ReasoningParams(
                rfp_id=rfp_id,
                start_date=start_date,
                end_date=end_date,
                min_free_fte=float(fte) if fte is not None else 0.5,
                top_k=10,
                location=location,
                seniority=seniority,
                max_rate=max_rate,
                include_debug=True,
            ),
        )
        return {"intent": intent, "query": text, "result": res}

    if intent == "scenario":
        pid, rid = _extract_ids_for_scenario(text)
        if not person_id:
            person_id = pid
        if not rfp_id:
            rfp_id = rid


        # Determine allocation (use float in query if present, else 0.5)
        alloc = float(fte) if fte is not None else 0.5

        res = simulate_move_to_rfp(
            neo,
            ScenarioParams(
                person_id=person_id,
                rfp_id=rfp_id,
                start_date=start_date,
                end_date=end_date,
                rfp_allocation=alloc,
                from_project_id=project_id,  # optional in query
                remove_from_project_allocation=alloc if project_id else None,
                project_min_capacity_after=0.5,
                backfill_min_free_fte=0.5,
                backfill_max_rate=max_rate,
                backfill_location=location,
                backfill_seniority=seniority,
                top_backfill=5,
            ),
        )
        return {"intent": intent, "query": text, "result": res}

    return {"intent": intent, "query": text, "error": "Unhandled intent."}


# -----------------------------
# CLI loop
# -----------------------------

HELP_TEXT = """
Commands / Examples:
  help
  exit

Counting:
  ilu senior Python dostępnych 2026-02-01 2026-02-28 0.5
  count senior Python 2026-02-01 2026-02-28 0.5

Temporal:
  kto wolny 2026-01-15 2026-03-31 Python 0.5
  available window 2026-01-15 2026-03-31 AWS 0.5

Filtering:
  pokaż AWS max 100
  show skills: AWS, React max 100
  list senior PL skills: Python AWS max 120 2026-01-15 2026-03-31 0.5

Aggregation:
  średnia stawek per seniority
  top skills
  top skills senior PL

Reasoning (matching):
  match rfp_001
  dopasuj rfp_001 0.5
  ranking rfp_001 2026-01-15 2026-03-31 0.5

Scenario (what-if):
  co jeśli przenieś p_001 do rfp_001 0.5
  what-if move p_001 to rfp_001 0.5
  scenario move p_001 rfp_001 proj_001 0.5

Notes:
  - Dates must be YYYY-MM-DD
  - Float like 0.5 is used as min_free_fte or allocation depending on intent
""".strip()


def main() -> None:
    cfg = Neo4jConfig.from_env()
    with Neo4jClient(cfg) as neo:
        if not neo.ping():
            raise RuntimeError("Neo4j ping failed. Check env vars/connection.")
        print("TalentMatch CLI connected ✅")
        print("Type 'help' for examples. Type 'exit' to quit.\n")

        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye 👋")
                break

            if not text:
                continue

            if text.lower() in {"exit", "quit", "q"}:
                print("Bye 👋")
                break

            if text.lower() in {"help", "h", "?"}:
                print(HELP_TEXT)
                continue

            try:
                payload = handle_query(neo, text)
                _pretty(payload)
            except Exception as e:
                _pretty({"query": text, "error": str(e)})


if __name__ == "__main__":
    main()
