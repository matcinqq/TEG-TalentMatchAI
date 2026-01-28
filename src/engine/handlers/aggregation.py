from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from src.graph.neo4j_client import Neo4jClient


@dataclass
class AggregationAParams:
    """
    A) Rate aggregation per seniority
    Optional filters let you slice (e.g., only PL or only seniors).
    """
    location: Optional[str] = None
    seniority: Optional[str] = None


@dataclass
class AggregationBParams:
    """
    B) Top skills by number of people who have them
    Optional filters: restrict population by location/seniority.
    """
    location: Optional[str] = None
    seniority: Optional[str] = None
    limit: int = 20


def aggregate_rates_by_seniority(
    neo: Neo4jClient,
    params: AggregationAParams = AggregationAParams(),
) -> Dict[str, Any]:
    """
    Returns count + avg/min/max rates grouped by seniority.
    Uses Person.rate_max as "headline" rate, but also reports min/max.
    """
    cypher = """
    MATCH (p:Person)
    WHERE
      ($location IS NULL OR p.location = $location)
      AND ($seniority IS NULL OR p.seniority = $seniority)
      AND p.rate_max IS NOT NULL

    RETURN
      p.seniority AS seniority,
      count(*) AS people_count,
      round(avg(p.rate_max), 2) AS avg_rate_max,
      min(p.rate_max) AS min_rate_max,
      max(p.rate_max) AS max_rate_max
    ORDER BY people_count DESC, seniority ASC
    """
    rows = neo.execute(
        cypher,
        {"location": params.location, "seniority": params.seniority},
        readonly=True,
    )

    return {
        "type": "aggregation_A_rates_by_seniority",
        "filters": {"location": params.location, "seniority": params.seniority},
        "rows": rows,
        "count": len(rows),
    }


def top_skills_by_people_count(
    neo: Neo4jClient,
    params: AggregationBParams = AggregationBParams(),
) -> Dict[str, Any]:
    """
    Returns top skills by the number of distinct people who have them.
    """
    cypher = """
    MATCH (p:Person)-[:HAS_SKILL]->(s:Skill)
    WHERE
      ($location IS NULL OR p.location = $location)
      AND ($seniority IS NULL OR p.seniority = $seniority)

    RETURN
      s.name_norm AS skill,
      count(DISTINCT p) AS people_count
    ORDER BY people_count DESC, skill ASC
    LIMIT $limit
    """
    rows = neo.execute(
        cypher,
        {
            "location": params.location,
            "seniority": params.seniority,
            "limit": int(params.limit),
        },
        readonly=True,
    )

    return {
        "type": "aggregation_B_top_skills_by_people_count",
        "filters": {
            "location": params.location,
            "seniority": params.seniority,
            "limit": params.limit,
        },
        "rows": rows,
        "count": len(rows),
    }


if __name__ == "__main__":
    from src.graph.neo4j_client import Neo4jConfig

    cfg = Neo4jConfig.from_env()
    with Neo4jClient(cfg) as neo:
        print(aggregate_rates_by_seniority(neo))
        print(top_skills_by_people_count(neo))
