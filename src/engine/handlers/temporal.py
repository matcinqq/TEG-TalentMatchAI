from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.graph.neo4j_client import Neo4jClient
from src.graph.upsert import norm_skill


@dataclass
class TemporalParams:
    # Time window (required for temporal availability queries)
    start_date: str                 # "YYYY-MM-DD"
    end_date: str                   # "YYYY-MM-DD"

    # Capacity constraints
    min_free_fte: float = 0.5       # e.g. 0.5 means at least half-time free

    # Optional filters
    skill: Optional[str] = None     # e.g. "Python"
    seniority: Optional[str] = None # e.g. "senior"
    location: Optional[str] = None  # e.g. "PL"
    max_rate: Optional[float] = None # e.g. 100

    # Output options
    limit: int = 50
    include_debug: bool = True      # include allocated/free numbers per person


def find_available_people(
    neo: Neo4jClient,
    params: TemporalParams,
) -> Dict[str, Any]:
    """
    Returns people who satisfy optional filters and have free_fte >= min_free_fte
    in the window [start_date, end_date] based on ASSIGNED_TO overlaps.

    free_fte = 1.0 - sum(allocation of overlapping assignments)
    """

    if params.min_free_fte < 0 or params.min_free_fte > 1.0:
        raise ValueError("min_free_fte must be in range [0.0, 1.0]")

    skill_norm = norm_skill(params.skill) if params.skill else None

    cypher = """
    MATCH (p:Person)
    WHERE
      ($seniority IS NULL OR p.seniority = $seniority)
      AND ($location IS NULL OR p.location = $location)
      AND ($max_rate IS NULL OR p.rate_max <= $max_rate)

    // Optional skill filter
    WITH p
    OPTIONAL MATCH (p)-[:HAS_SKILL]->(s:Skill)
    WITH p, collect(s.name_norm) AS skills
    WHERE ($skill_norm IS NULL OR $skill_norm IN skills)

    // Gather overlapping assignments (ASSIGNED_TO)
    WITH p
    OPTIONAL MATCH (p)-[a:ASSIGNED_TO]->(pr:Project)
    WHERE a.start_date <= date($end_date)
      AND a.end_date   >= date($start_date)

    WITH
      p,
      coalesce(sum(a.allocation), 0.0) AS allocated,
      collect(DISTINCT CASE WHEN pr IS NULL THEN NULL ELSE pr.project_id END) AS project_ids

    WITH
      p,
      allocated,
      (1.0 - allocated) AS free_fte,
      [x IN project_ids WHERE x IS NOT NULL] AS active_project_ids

    WHERE free_fte >= $min_free_fte

    RETURN
      p.person_id AS person_id,
      p.name AS name,
      p.seniority AS seniority,
      p.location AS location,
      p.rate_min AS rate_min,
      p.rate_max AS rate_max,
      allocated AS allocated_fte,
      free_fte AS free_fte,
      active_project_ids AS active_project_ids

    ORDER BY free_fte DESC, p.rate_max ASC, p.name ASC
    LIMIT $limit
    """

    rows: List[Dict[str, Any]] = neo.execute(
        cypher,
        {
            "start_date": params.start_date,
            "end_date": params.end_date,
            "min_free_fte": float(params.min_free_fte),
            "skill_norm": skill_norm,
            "seniority": params.seniority,
            "location": params.location,
            "max_rate": params.max_rate,
            "limit": int(params.limit),
        },
        readonly=True,
    )

    # Optionally strip debug fields (allocated/free/projects)
    if not params.include_debug:
        for r in rows:
            r.pop("allocated_fte", None)
            r.pop("free_fte", None)
            r.pop("active_project_ids", None)

    return {
        "window": {
            "start_date": params.start_date,
            "end_date": params.end_date,
        },
        "filters": {
            "min_free_fte": params.min_free_fte,
            "skill": params.skill,
            "seniority": params.seniority,
            "location": params.location,
            "max_rate": params.max_rate,
            "limit": params.limit,
        },
        "results": rows,
        "count": len(rows),
    }


# Tiny CLI smoke test
if __name__ == "__main__":
    from src.graph.neo4j_client import Neo4jConfig

    cfg = Neo4jConfig.from_env()
    with Neo4jClient(cfg) as neo:
        res = find_available_people(
            neo,
            TemporalParams(
                start_date="2026-01-15",
                end_date="2026-03-31",
                min_free_fte=0.5,
                skill="Python",
                seniority=None,
                location=None,
                max_rate=None,
                limit=50,
                include_debug=True,
            ),
        )
        print(res)
