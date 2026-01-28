from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.graph.neo4j_client import Neo4jClient
from src.graph.upsert import norm_skill


@dataclass
class FilteringParams:
    # Optional filters
    seniority: Optional[str] = None
    location: Optional[str] = None
    max_rate: Optional[float] = None

    # Skill filtering
    skills: Optional[List[str]] = None        # e.g. ["AWS", "Terraform"]
    skills_mode: str = "all"                  # "all" or "any"

    # Optional availability filter (temporal)
    start_date: Optional[str] = None          # "YYYY-MM-DD"
    end_date: Optional[str] = None            # "YYYY-MM-DD"
    min_free_fte: float = 0.0                 # if window provided, enforce free_fte >= this

    # Output options
    limit: int = 50
    include_debug: bool = True


def filter_people(
    neo: Neo4jClient,
    params: FilteringParams,
) -> Dict[str, Any]:
    if params.skills_mode not in ("all", "any"):
        raise ValueError("skills_mode must be 'all' or 'any'")

    skills_norm: Optional[List[str]] = None
    if params.skills:
        tmp = [norm_skill(s) for s in params.skills]
        tmp = [s for s in tmp if s]  # drop empty after normalization
        skills_norm = tmp or None    # IMPORTANT: empty list => treat as no filter

    use_window = bool(params.start_date and params.end_date)

    # Two cypher variants:
    # - If skills are provided -> MATCH skills (hard filter)
    # - If no skills -> OPTIONAL MATCH (collect skills for display)
    if skills_norm:
        cypher = """
        MATCH (p:Person)
        WHERE
          ($seniority IS NULL OR p.seniority = $seniority)
          AND ($location IS NULL OR p.location = $location)
          AND ($max_rate IS NULL OR p.rate_max <= $max_rate)

        // Hard skill match (ensures people returned actually have the skill edges)
        MATCH (p)-[:HAS_SKILL]->(s:Skill)
        WITH p, collect(DISTINCT s.name_norm) AS person_skills

        WHERE
          (
            $skills_mode = "any" AND any(x IN $skills_norm WHERE x IN person_skills)
          )
          OR
          (
            $skills_mode = "all" AND all(x IN $skills_norm WHERE x IN person_skills)
          )

        // Optional availability filtering in time window
        WITH p, person_skills
        OPTIONAL MATCH (p)-[a:ASSIGNED_TO]->(:Project)
        WHERE
          ($use_window = false)
          OR
          (
            a.start_date <= date($end_date)
            AND a.end_date >= date($start_date)
          )

        WITH
          p,
          person_skills,
          coalesce(sum(CASE WHEN $use_window THEN a.allocation ELSE 0 END), 0.0) AS allocated

        WITH
          p,
          person_skills,
          allocated,
          (1.0 - allocated) AS free_fte

        WHERE ($use_window = false) OR (free_fte >= $min_free_fte)

        RETURN
          p.person_id AS person_id,
          p.name AS name,
          p.seniority AS seniority,
          p.location AS location,
          p.rate_min AS rate_min,
          p.rate_max AS rate_max,
          person_skills AS skills,
          allocated AS allocated_fte,
          free_fte AS free_fte

        ORDER BY p.rate_max ASC, p.name ASC
        LIMIT $limit
        """
    else:
        cypher = """
        MATCH (p:Person)
        WHERE
          ($seniority IS NULL OR p.seniority = $seniority)
          AND ($location IS NULL OR p.location = $location)
          AND ($max_rate IS NULL OR p.rate_max <= $max_rate)

        // Collect person's skills for display
        WITH p
        OPTIONAL MATCH (p)-[:HAS_SKILL]->(s:Skill)
        WITH p, collect(DISTINCT s.name_norm) AS person_skills

        // Optional availability filtering in time window
        WITH p, person_skills
        OPTIONAL MATCH (p)-[a:ASSIGNED_TO]->(:Project)
        WHERE
          ($use_window = false)
          OR
          (
            a.start_date <= date($end_date)
            AND a.end_date >= date($start_date)
          )

        WITH
          p,
          person_skills,
          coalesce(sum(CASE WHEN $use_window THEN a.allocation ELSE 0 END), 0.0) AS allocated

        WITH
          p,
          person_skills,
          allocated,
          (1.0 - allocated) AS free_fte

        WHERE ($use_window = false) OR (free_fte >= $min_free_fte)

        RETURN
          p.person_id AS person_id,
          p.name AS name,
          p.seniority AS seniority,
          p.location AS location,
          p.rate_min AS rate_min,
          p.rate_max AS rate_max,
          person_skills AS skills,
          allocated AS allocated_fte,
          free_fte AS free_fte

        ORDER BY p.rate_max ASC, p.name ASC
        LIMIT $limit
        """

    rows: List[Dict[str, Any]] = neo.execute(
        cypher,
        {
            "seniority": params.seniority,
            "location": params.location,
            "max_rate": params.max_rate,
            "skills_norm": skills_norm,
            "skills_mode": params.skills_mode,
            "use_window": use_window,
            "start_date": params.start_date,
            "end_date": params.end_date,
            "min_free_fte": float(params.min_free_fte),
            "limit": int(params.limit),
        },
        readonly=True,
    )

    # Safety-net: if skills were requested, enforce them in Python too.
    if skills_norm:
        sset = set(skills_norm)
        filtered = []
        for r in rows:
            person_sk = set((r.get("skills") or []))
            if params.skills_mode == "any":
                if person_sk.intersection(sset):
                    filtered.append(r)
            else:  # "all"
                if sset.issubset(person_sk):
                    filtered.append(r)
        rows = filtered

    if not params.include_debug:
        for r in rows:
            r.pop("allocated_fte", None)
            r.pop("free_fte", None)

    return {
        "filters": {
            "seniority": params.seniority,
            "location": params.location,
            "max_rate": params.max_rate,
            "skills": params.skills,
            "skills_mode": params.skills_mode,
            "start_date": params.start_date,
            "end_date": params.end_date,
            "min_free_fte": params.min_free_fte,
            "limit": params.limit,
        },
        "results": rows,
        "count": len(rows),
    }


if __name__ == "__main__":
    from src.graph.neo4j_client import Neo4jConfig

    cfg = Neo4jConfig.from_env()
    with Neo4jClient(cfg) as neo:
        res = filter_people(
            neo,
            FilteringParams(
                skills=["AWS"],
                skills_mode="any",
                max_rate=100,
                limit=50,
                include_debug=True,
            ),
        )
        print(res)
