from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.graph.neo4j_client import Neo4jClient
from src.graph.upsert import norm_skill


@dataclass
class CountingParams:
    skill: Optional[str] = None              # e.g. "Python"
    seniority: Optional[str] = None          # e.g. "senior"
    start_date: Optional[str] = None         # "YYYY-MM-DD"
    end_date: Optional[str] = None           # "YYYY-MM-DD"
    min_free_fte: float = 0.5                # default threshold


def count_available_people(
    neo: Neo4jClient,
    params: CountingParams,
) -> Dict[str, Any]:
    """
    Counts people matching (skill, seniority) who have >= min_free_fte free capacity
    between start_date and end_date (inclusive-ish; we treat overlap on allocations).

    Availability model (MVP):
      free_fte = 1.0 - sum(ASSIGNED_TO.allocation overlaps window)
      If no assignments overlap => sum = 0 => free_fte = 1.0
    """

    skill_norm = norm_skill(params.skill) if params.skill else None

    # Default window: if not provided, just ignore capacity filtering.
    # (But in practice, for BI temporal queries you'll pass both.)
    use_window = bool(params.start_date and params.end_date)

    cypher = """
    MATCH (p:Person)
    // optional seniority filter
    WHERE ($seniority IS NULL OR p.seniority = $seniority)

    // optional skill filter
    WITH p
    OPTIONAL MATCH (p)-[:HAS_SKILL]->(s:Skill)
    WITH p, collect(s.name_norm) AS skills
    WHERE ($skill_norm IS NULL OR $skill_norm IN skills)

    // compute allocated FTE overlapping window
    WITH p
    OPTIONAL MATCH (p)-[a:ASSIGNED_TO]->(:Project)
    WHERE
      ($use_window = false)
      OR
      (
        a.start_date <= date($end_date)
        AND a.end_date >= date($start_date)
      )
    WITH p, coalesce(sum(CASE WHEN $use_window THEN a.allocation ELSE 0 END), 0.0) AS allocated

    WITH p, (1.0 - allocated) AS free_fte
    WHERE ($use_window = false) OR (free_fte >= $min_free_fte)

    RETURN count(DISTINCT p) AS count,
           collect(DISTINCT p.person_id) AS person_ids
    """

    rows = neo.execute(
        cypher,
        {
            "seniority": params.seniority,
            "skill_norm": skill_norm,
            "use_window": use_window,
            "start_date": params.start_date,
            "end_date": params.end_date,
            "min_free_fte": float(params.min_free_fte),
        },
        readonly=True,
    )

    out = rows[0] if rows else {"count": 0, "person_ids": []}

    return {
        "count": int(out.get("count", 0)),
        "person_ids": out.get("person_ids", []),
        "filters": {
            "skill": params.skill,
            "seniority": params.seniority,
            "start_date": params.start_date,
            "end_date": params.end_date,
            "min_free_fte": params.min_free_fte,
        },
    }


# Optional tiny CLI smoke test
if __name__ == "__main__":
    from src.graph.neo4j_client import Neo4jConfig

    cfg = Neo4jConfig.from_env()
    with Neo4jClient(cfg) as neo:
        res = count_available_people(
            neo,
            CountingParams(
                skill="Python",
                seniority="senior",
                start_date="2026-02-01",
                end_date="2026-02-28",
                min_free_fte=0.5,
            ),
        )
        print(res)
