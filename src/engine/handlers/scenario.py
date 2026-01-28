from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

from src.graph.neo4j_client import Neo4jClient
from src.graph.upsert import norm_skill


@dataclass
class ScenarioParams:
    """
    MVP scenario:
      - Move a person to an RFP for a given allocation in a window.
      - Optionally reduce/removes allocation from a specific project in the same window.
      - Compute before/after free_fte and project capacity deltas.
      - Suggest backfill candidates.

    Notes:
      - We do NOT write changes back to Neo4j; simulation is in-memory.
      - Availability model assumes baseline capacity = 1.0 FTE per person.
    """
    person_id: str
    rfp_id: str

    # If None -> use RFP start/end dates
    start_date: Optional[str] = None
    end_date: Optional[str] = None

    # Allocation person will spend on the RFP in the window
    rfp_allocation: float = 0.5

    # Optional: take capacity from a specific project
    from_project_id: Optional[str] = None
    remove_from_project_allocation: Optional[float] = None  # if None and from_project_id set -> remove up to rfp_allocation

    # Risk thresholds
    min_free_fte_required_after: float = 0.0     # e.g. require at least 0.0 after (usually 0)
    project_min_capacity_after: float = 0.5      # if project capacity falls below -> risk

    # Backfill search filters
    backfill_min_free_fte: float = 0.5
    backfill_max_rate: Optional[float] = None
    backfill_location: Optional[str] = None
    backfill_seniority: Optional[str] = None
    top_backfill: int = 5


# ----------------------------
# Graph fetchers
# ----------------------------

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


def _get_person_assignments(neo: Neo4jClient, person_id: str, start_date: str, end_date: str) -> List[Dict[str, Any]]:
    q = """
    MATCH (p:Person {person_id: $person_id})-[a:ASSIGNED_TO]->(pr:Project)
    WHERE a.start_date <= date($end_date)
      AND a.end_date   >= date($start_date)
    RETURN
      pr.project_id AS project_id,
      a.allocation AS allocation,
      toString(a.start_date) AS start_date,
      toString(a.end_date) AS end_date
    ORDER BY pr.project_id
    """
    return neo.execute(q, {"person_id": person_id, "start_date": start_date, "end_date": end_date}, readonly=True)


def _get_project_capacity(neo: Neo4jClient, project_id: str, start_date: str, end_date: str) -> float:
    q = """
    MATCH (:Person)-[a:ASSIGNED_TO]->(pr:Project {project_id: $project_id})
    WHERE a.start_date <= date($end_date)
      AND a.end_date   >= date($start_date)
    RETURN coalesce(sum(a.allocation), 0.0) AS capacity
    """
    rows = neo.execute(q, {"project_id": project_id, "start_date": start_date, "end_date": end_date}, readonly=True)
    return float(rows[0]["capacity"]) if rows else 0.0


def _get_rfp_required_skills(neo: Neo4jClient, rfp_id: str) -> List[str]:
    q = """
    MATCH (r:RFP {rfp_id: $rfp_id})-[rel:NEEDS_SKILL]->(s:Skill)
    WHERE coalesce(rel.priority, "required") = "required"
    RETURN collect(DISTINCT s.name_norm) AS skills
    """
    rows = neo.execute(q, {"rfp_id": rfp_id}, readonly=True)
    if not rows:
        return []
    return [x for x in (rows[0].get("skills") or []) if x]


def _get_candidate_pool_for_backfill(
    neo: Neo4jClient,
    required_skills: List[str],
    start_date: str,
    end_date: str,
    min_free_fte: float,
    max_rate: Optional[float],
    location: Optional[str],
    seniority: Optional[str],
    limit: int,
) -> List[Dict[str, Any]]:
    """
    Candidates who:
      - have ANY required skill (fast filter)
      - have free_fte >= min_free_fte in the window
      - satisfy optional filters
    """
    q = """
    MATCH (p:Person)
    WHERE
      ($location IS NULL OR p.location = $location)
      AND ($seniority IS NULL OR p.seniority = $seniority)
      AND ($max_rate IS NULL OR p.rate_max <= $max_rate)

    OPTIONAL MATCH (p)-[:HAS_SKILL]->(s:Skill)
    WITH p, collect(DISTINCT s.name_norm) AS skills
    WHERE
      size($required_skills) = 0
      OR any(req IN $required_skills WHERE req IN skills)

    OPTIONAL MATCH (p)-[a:ASSIGNED_TO]->(:Project)
    WHERE a.start_date <= date($end_date)
      AND a.end_date   >= date($start_date)

    WITH p, skills, coalesce(sum(a.allocation), 0.0) AS allocated
    WITH p, skills, allocated, (1.0 - allocated) AS free_fte
    WHERE free_fte >= $min_free_fte

    RETURN
      p.person_id AS person_id,
      p.name AS name,
      p.seniority AS seniority,
      p.location AS location,
      p.rate_max AS rate_max,
      free_fte AS free_fte,
      skills AS skills
    ORDER BY free_fte DESC, p.rate_max ASC, p.name ASC
    LIMIT $limit
    """
    return neo.execute(
        q,
        {
            "required_skills": required_skills,
            "start_date": start_date,
            "end_date": end_date,
            "min_free_fte": float(min_free_fte),
            "max_rate": max_rate,
            "location": location,
            "seniority": seniority,
            "limit": int(limit),
        },
        readonly=True,
    )


# ----------------------------
# Simulation logic
# ----------------------------

def _sum_alloc(assignments: List[Dict[str, Any]]) -> float:
    return float(sum(float(a.get("allocation") or 0.0) for a in assignments))


def simulate_move_to_rfp(
    neo: Neo4jClient,
    params: ScenarioParams,
) -> Dict[str, Any]:
    if params.rfp_allocation < 0 or params.rfp_allocation > 1.0:
        raise ValueError("rfp_allocation must be in range [0.0, 1.0]")

    # Resolve window
    start_date = params.start_date
    end_date = params.end_date
    if not (start_date and end_date):
        rfp_start, rfp_end = _get_rfp_window(neo, params.rfp_id)
        start_date = start_date or rfp_start
        end_date = end_date or rfp_end
    if not (start_date and end_date):
        raise ValueError("No time window provided and RFP has no start_date/end_date.")

    # Fetch person assignments in window
    assignments = _get_person_assignments(neo, params.person_id, start_date, end_date)
    allocated_before = _sum_alloc(assignments)
    free_before = 1.0 - allocated_before

    # Decide how much to remove from from_project_id (if provided)
    remove_project_delta = 0.0
    adjusted_assignments = [dict(a) for a in assignments]

    if params.from_project_id:
        # how much do we remove?
        target_remove = params.remove_from_project_allocation
        if target_remove is None:
            target_remove = params.rfp_allocation

        # find assignment entry for that project in this window
        found = False
        for a in adjusted_assignments:
            if a.get("project_id") == params.from_project_id:
                found = True
                current = float(a.get("allocation") or 0.0)
                remove_amt = min(current, float(target_remove))
                a["allocation"] = round(current - remove_amt, 6)
                remove_project_delta = remove_amt
                break

        # If person isn't assigned to that project in this window, we can't remove it
        if not found:
            remove_project_delta = 0.0

    # Add RFP allocation on top (simulation)
    allocated_after = _sum_alloc(adjusted_assignments) + float(params.rfp_allocation)
    free_after = 1.0 - allocated_after

    # Risks for the person
    risks: List[str] = []
    if free_after + 1e-9 < params.min_free_fte_required_after:
        risks.append(
            f"Person free_fte after simulation ({free_after:.2f}) is below required minimum ({params.min_free_fte_required_after:.2f})."
        )
    if allocated_after > 1.0 + 1e-9:
        risks.append(f"Person is over-allocated after simulation (allocated_fte={allocated_after:.2f} > 1.0).")

    # Project capacity impact (if we removed from a project)
    project_impact: Optional[Dict[str, Any]] = None
    if params.from_project_id and remove_project_delta > 0:
        cap_before = _get_project_capacity(neo, params.from_project_id, start_date, end_date)
        cap_after = cap_before - remove_project_delta
        project_impact = {
            "project_id": params.from_project_id,
            "capacity_before": round(cap_before, 6),
            "capacity_after": round(cap_after, 6),
            "delta": round(-remove_project_delta, 6),
            "threshold": params.project_min_capacity_after,
            "risk": cap_after + 1e-9 < params.project_min_capacity_after,
        }
        if project_impact["risk"]:
            risks.append(
                f"Project {params.from_project_id} capacity drops below threshold ({cap_after:.2f} < {params.project_min_capacity_after:.2f})."
            )

    # Backfill suggestions (use required skills from RFP)
    rfp_required_skills = _get_rfp_required_skills(neo, params.rfp_id)

    backfill_candidates = _get_candidate_pool_for_backfill(
        neo,
        required_skills=rfp_required_skills,
        start_date=start_date,
        end_date=end_date,
        min_free_fte=params.backfill_min_free_fte,
        max_rate=params.backfill_max_rate,
        location=params.backfill_location,
        seniority=params.backfill_seniority,
        limit=params.top_backfill + 5,  # little extra
    )

    # Do not suggest the moved person as backfill
    backfill_candidates = [c for c in backfill_candidates if c.get("person_id") != params.person_id]
    backfill_candidates = backfill_candidates[: params.top_backfill]

    return {
        "scenario": "move_person_to_rfp",
        "input": {
            "person_id": params.person_id,
            "rfp_id": params.rfp_id,
            "start_date": start_date,
            "end_date": end_date,
            "rfp_allocation": params.rfp_allocation,
            "from_project_id": params.from_project_id,
            "remove_from_project_allocation": params.remove_from_project_allocation,
        },
        "person_before": {
            "assignments_in_window": assignments,
            "allocated_fte": round(allocated_before, 6),
            "free_fte": round(free_before, 6),
        },
        "person_after": {
            "assignments_in_window_adjusted": adjusted_assignments,
            "rfp_allocation_added": params.rfp_allocation,
            "allocated_fte": round(allocated_after, 6),
            "free_fte": round(free_after, 6),
        },
        "project_impact": project_impact,
        "rfp_required_skills": rfp_required_skills,
        "backfill_suggestions": backfill_candidates,
        "risks": risks,
    }


if __name__ == "__main__":
    from src.graph.neo4j_client import Neo4jConfig

    cfg = Neo4jConfig.from_env()
    with Neo4jClient(cfg) as neo:
        out = simulate_move_to_rfp(
            neo,
            ScenarioParams(
                person_id="p_001",
                rfp_id="rfp_001",
                rfp_allocation=0.5,
                from_project_id="proj_001",
                remove_from_project_allocation=0.5,
                project_min_capacity_after=0.5,
                top_backfill=5,
            ),
        )
        print(out)
