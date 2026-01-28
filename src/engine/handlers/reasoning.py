from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.graph.neo4j_client import Neo4jClient


# --- helpers for comparing skill level strings ---
_LEVEL_ORDER = {
    "basic": 1,
    "beginner": 1,
    "intermediate": 2,
    "mid": 2,
    "advanced": 3,
    "expert": 4,
}


def _level_to_int(level: Optional[str]) -> int:
    if not level:
        return 0
    return _LEVEL_ORDER.get(level.strip().lower(), 0)


def _safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except Exception:
        return None


@dataclass
class ReasoningParams:
    rfp_id: str

    # If None -> take from RFP node (start_date/end_date)
    start_date: Optional[str] = None
    end_date: Optional[str] = None

    min_free_fte: float = 0.5
    top_k: int = 10

    # scoring weights (sum doesn't have to be 1.0, we normalize internally)
    w_required: float = 0.7
    w_nice: float = 0.3

    # optional filters on people
    location: Optional[str] = None
    seniority: Optional[str] = None
    max_rate: Optional[float] = None

    include_debug: bool = True


def _get_rfp_window(neo: Neo4jClient, rfp_id: str) -> Tuple[Optional[str], Optional[str]]:
    q = """
    MATCH (r:RFP {rfp_id: $rfp_id})
    RETURN
      CASE WHEN r.start_date IS NULL THEN NULL ELSE toString(r.start_date) END AS start_date,
      CASE WHEN r.end_date   IS NULL THEN NULL ELSE toString(r.end_date)   END AS end_date
    """
    rows = neo.execute(q, {"rfp_id": rfp_id}, readonly=True)
    if not rows:
        return None, None
    return rows[0].get("start_date"), rows[0].get("end_date")


def _get_rfp_requirements(neo: Neo4jClient, rfp_id: str) -> List[Dict[str, Any]]:
    q = """
    MATCH (r:RFP {rfp_id: $rfp_id})-[rel:NEEDS_SKILL]->(s:Skill)
    RETURN
      s.name_norm AS skill,
      coalesce(rel.priority, "required") AS priority,
      rel.min_years AS min_years,
      rel.level AS level,
      rel.count AS count
    ORDER BY priority ASC, skill ASC
    """
    return neo.execute(q, {"rfp_id": rfp_id}, readonly=True)


def _get_candidate_pool(
    neo: Neo4jClient,
    *,
    required_skills: List[str],
    start_date: str,
    end_date: str,
    location: Optional[str],
    seniority: Optional[str],
    max_rate: Optional[float],
) -> List[Dict[str, Any]]:
    """
    Pull candidates that have at least one required skill (fast narrowing),
    plus their skills + free_fte in the window.
    """
    q = """
    MATCH (p:Person)
    WHERE
      ($location IS NULL OR p.location = $location)
      AND ($seniority IS NULL OR p.seniority = $seniority)
      AND ($max_rate IS NULL OR p.rate_max <= $max_rate)

    OPTIONAL MATCH (p)-[hs:HAS_SKILL]->(s:Skill)
    WITH p, collect(DISTINCT {
      skill: s.name_norm,
      years: hs.years,
      level: hs.level
    }) AS skills

    WITH p, skills, [x IN skills | x.skill] AS skill_names
    WHERE any(req IN $required_skills WHERE req IN skill_names)

    OPTIONAL MATCH (p)-[a:ASSIGNED_TO]->(:Project)
    WHERE a.start_date <= date($end_date)
      AND a.end_date   >= date($start_date)

    WITH
      p,
      skills,
      coalesce(sum(a.allocation), 0.0) AS allocated,
      (1.0 - coalesce(sum(a.allocation), 0.0)) AS free_fte

    RETURN
      p.person_id AS person_id,
      p.name AS name,
      p.seniority AS seniority,
      p.location AS location,
      p.rate_min AS rate_min,
      p.rate_max AS rate_max,
      skills AS skills,
      allocated AS allocated_fte,
      free_fte AS free_fte
    """
    return neo.execute(
        q,
        {
            "required_skills": required_skills,
            "start_date": start_date,
            "end_date": end_date,
            "location": location,
            "seniority": seniority,
            "max_rate": max_rate,
        },
        readonly=True,
    )


def _build_skill_map(skills_list: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Convert list of {skill, years, level} into dict by skill name_norm.
    """
    out: Dict[str, Dict[str, Any]] = {}
    for item in skills_list or []:
        sk = item.get("skill")
        if not sk:
            continue
        out[str(sk)] = item
    return out


def _skill_satisfied(req: Dict[str, Any], person_skill: Optional[Dict[str, Any]]) -> bool:
    if not person_skill:
        return False

    # Check years if specified
    min_years = _safe_float(req.get("min_years"))
    if min_years is not None:
        yrs = _safe_float(person_skill.get("years")) or 0.0
        if yrs + 1e-9 < min_years:
            return False

    # Check level if specified
    req_level = req.get("level")
    if req_level:
        if _level_to_int(person_skill.get("level")) < _level_to_int(req_level):
            return False

    return True


def match_people_to_rfp(
    neo: Neo4jClient,
    params: ReasoningParams,
) -> Dict[str, Any]:
    # 1) requirements
    reqs = _get_rfp_requirements(neo, params.rfp_id)
    if not reqs:
        raise ValueError(f"No requirements found for RFP: {params.rfp_id}")

    required_reqs = [r for r in reqs if str(r.get("priority", "required")).lower() == "required"]
    nice_reqs = [r for r in reqs if str(r.get("priority", "")).lower() != "required"]

    required_skills = [r["skill"] for r in required_reqs if r.get("skill")]
    if not required_skills:
        # If everything is nice-to-have, don't narrow by required skills
        required_skills = [r["skill"] for r in reqs if r.get("skill")]

    # 2) resolve time window
    start_date = params.start_date
    end_date = params.end_date
    if not (start_date and end_date):
        rfp_start, rfp_end = _get_rfp_window(neo, params.rfp_id)
        start_date = start_date or rfp_start
        end_date = end_date or rfp_end

    if not (start_date and end_date):
        raise ValueError("No time window provided and RFP has no start_date/end_date.")

    # 3) candidates
    candidates = _get_candidate_pool(
        neo,
        required_skills=required_skills,
        start_date=start_date,
        end_date=end_date,
        location=params.location,
        seniority=params.seniority,
        max_rate=params.max_rate,
    )

    # 4) score & explain
    scored: List[Dict[str, Any]] = []
    total_required = max(len(required_reqs), 1)  # avoid div-by-zero
    total_nice = max(len(nice_reqs), 1)

    w_sum = (params.w_required + params.w_nice) or 1.0
    w_required = params.w_required / w_sum
    w_nice = params.w_nice / w_sum

    for c in candidates:
        free_fte = float(c.get("free_fte") or 0.0)
        if free_fte + 1e-9 < params.min_free_fte:
            continue  # hard gate for MVP

        skill_map = _build_skill_map(c.get("skills") or [])

        satisfied_required = []
        missing_required = []
        satisfied_nice = []
        missing_nice = []

        for r in required_reqs:
            sk = r.get("skill")
            ok = _skill_satisfied(r, skill_map.get(sk))
            (satisfied_required if ok else missing_required).append(sk)

        for r in nice_reqs:
            sk = r.get("skill")
            ok = _skill_satisfied(r, skill_map.get(sk))
            (satisfied_nice if ok else missing_nice).append(sk)

        cov_required = len(satisfied_required) / total_required if required_reqs else 1.0
        cov_nice = len(satisfied_nice) / total_nice if nice_reqs else 0.0

        score = w_required * cov_required + w_nice * cov_nice

        row = {
            "person_id": c.get("person_id"),
            "name": c.get("name"),
            "seniority": c.get("seniority"),
            "location": c.get("location"),
            "rate_min": c.get("rate_min"),
            "rate_max": c.get("rate_max"),
            "free_fte": free_fte,
            "score": round(float(score), 6),
            "coverage_required": round(float(cov_required), 6),
            "coverage_nice": round(float(cov_nice), 6),
            "satisfied_required": satisfied_required,
            "missing_required": missing_required,
            "satisfied_nice": satisfied_nice,
            "missing_nice": missing_nice,
        }

        if params.include_debug:
            row["allocated_fte"] = float(c.get("allocated_fte") or 0.0)
            row["skills"] = sorted([x for x in (skill_map.keys())])

        scored.append(row)

    # sort: by score desc, then free_fte desc, then rate_max asc
    scored.sort(key=lambda x: (-x["score"], -(x.get("free_fte") or 0.0), (x.get("rate_max") or 10**9), (x.get("name") or "")))

    return {
        "rfp_id": params.rfp_id,
        "window": {"start_date": start_date, "end_date": end_date},
        "filters": {
            "min_free_fte": params.min_free_fte,
            "location": params.location,
            "seniority": params.seniority,
            "max_rate": params.max_rate,
            "top_k": params.top_k,
        },
        "requirements": reqs,
        "results": scored[: params.top_k],
        "count": len(scored[: params.top_k]),
        "candidates_considered": len(candidates),
    }


if __name__ == "__main__":
    from src.graph.neo4j_client import Neo4jConfig

    cfg = Neo4jConfig.from_env()
    with Neo4jClient(cfg) as neo:
        out = match_people_to_rfp(
            neo,
            ReasoningParams(
                rfp_id="rfp_001",
                min_free_fte=0.5,
                top_k=5,
                include_debug=True,
            ),
        )
        print(out)
