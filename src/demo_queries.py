from __future__ import annotations

import json
from typing import Any, Dict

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




def _pretty(title: str, payload: Dict[str, Any]) -> None:
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def main() -> None:
    cfg = Neo4jConfig.from_env()
    with Neo4jClient(cfg) as neo:
        assert neo.ping()
        print("Connected ✅")

        # 1) COUNTING — Senior Python available in Feb 2026
        counting_res = count_available_people(
            neo,
            CountingParams(
                skill="Python",
                seniority="senior",
                start_date="2026-02-01",
                end_date="2026-02-28",
                min_free_fte=0.5,
            ),
        )
        _pretty("1) COUNTING: Senior Python available in Feb 2026 (>=0.5 FTE)", counting_res)

        # 2) TEMPORAL — Available in RFP window, with Python skill
        temporal_res = find_available_people(
            neo,
            TemporalParams(
                start_date="2026-01-15",
                end_date="2026-03-31",
                min_free_fte=0.5,
                skill="Python",
                limit=50,
                include_debug=True,
            ),
        )
        _pretty("2) TEMPORAL: People free >=0.5 FTE in 2026-01-15..2026-03-31 with Python", temporal_res)

        # 3) FILTERING — AWS, max rate 100
        filtering_res = filter_people(
            neo,
            FilteringParams(
                skills=["AWS"],
                skills_mode="any",
                max_rate=100,
                limit=50,
                include_debug=True,
            ),
        )
        _pretty("3) FILTERING: People with AWS (any), rate_max <= 100", filtering_res)

        # 4) FILTERING + TEMPORAL — AWS, rate <= 100, free >= 0.5 in the window
        filtering_temporal_res = filter_people(
            neo,
            FilteringParams(
                skills=["AWS"],
                skills_mode="any",
                max_rate=100,
                start_date="2026-01-15",
                end_date="2026-03-31",
                min_free_fte=0.5,
                limit=50,
                include_debug=True,
            ),
        )
        _pretty("4) FILTERING+TEMPORAL: AWS, rate<=100, free>=0.5 in 2026-01-15..2026-03-31", filtering_temporal_res)
        
        # 5) AGGREGATION A — rates by seniority
        agg_a = aggregate_rates_by_seniority(
            neo,
            AggregationAParams(),
        )
        _pretty("5) AGGREGATION A: rate_max stats by seniority", agg_a)

        # 6) AGGREGATION B — top skills by people count
        agg_b = top_skills_by_people_count(
            neo,
            AggregationBParams(limit=20),
        )
        _pretty("6) AGGREGATION B: top skills by people count", agg_b)

                # 7) REASONING — match people to RFP
        reasoning_res = match_people_to_rfp(
            neo,
            ReasoningParams(
                rfp_id="rfp_001",
                min_free_fte=0.5,
                top_k=5,
                include_debug=True,
            ),
        )
        _pretty("7) REASONING: Top matches for rfp_001 with explanation", reasoning_res)
        
                # 8) SCENARIO — what-if move person to RFP
        scenario_res = simulate_move_to_rfp(
            neo,
            ScenarioParams(
                person_id="p_001",
                rfp_id="rfp_001",
                rfp_allocation=0.5,
                from_project_id="proj_001",
                remove_from_project_allocation=0.5,
                project_min_capacity_after=0.5,
                backfill_min_free_fte=0.5,
                top_backfill=5,
            ),
        )
        _pretty("8) SCENARIO: What-if move p_001 to rfp_001 (0.5 FTE) and remove 0.5 from proj_001", scenario_res)




if __name__ == "__main__":
    main()
