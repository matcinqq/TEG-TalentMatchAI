from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from src.graph.neo4j_client import Neo4jClient, Neo4jConfig
from src.graph.upsert import (
    PersonUpsert,
    ProjectUpsert,
    RfpUpsert,
    upsert_person,
    upsert_project,
    upsert_rfp,
    link_person_skill,
    link_worked_on,
    link_assigned_to,
    link_rfp_skill_direct,
    upsert_cv_payload,
    upsert_rfp_payload,
)

GENERATED_DIR = Path("data/fixtures/generated")


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _seed_assignments(neo: Neo4jClient, assignments_path: Path) -> None:
    payload = _load_json(assignments_path)
    for a in payload.get("assignments", []):
        upsert_project(
            neo,
            ProjectUpsert(
                project_id=a["project_id"],
                name=a.get("project_name"),
                client=a.get("client"),
                domain=a.get("domain"),
            ),
        )

        link_assigned_to(
            neo,
            person_id=a["person_id"],
            project_id=a["project_id"],
            allocation=float(a["allocation"]),
            start_date=a["start_date"],
            end_date=a["end_date"],
        )


def seed_generated(neo: Neo4jClient, base_dir: Path = GENERATED_DIR) -> None:
    if not base_dir.exists():
        raise FileNotFoundError(f"Generated fixtures directory not found: {base_dir}")

    cv_paths = sorted(base_dir.glob("cv_*.json"))
    rfp_paths = sorted(base_dir.glob("rfp_*.json"))
    asg_paths = sorted(base_dir.glob("assignments_*.json"))

    if not cv_paths:
        raise FileNotFoundError("No generated CV files found.")
    if not asg_paths:
        raise FileNotFoundError("No generated assignments files found.")

    for p in cv_paths:
        upsert_cv_payload(neo, _load_json(p))
    print(f"Seeded generated CVs ✅ ({len(cv_paths)})")

    for p in rfp_paths:
        upsert_rfp_payload(neo, _load_json(p))
    print(f"Seeded generated RFPs ✅ ({len(rfp_paths)})")

    total_asg = 0
    for p in asg_paths:
        payload = _load_json(p)
        for a in payload.get("assignments", []):
            link_assigned_to(
                neo,
                person_id=a["person_id"],
                project_id=a["project_id"],
                allocation=float(a["allocation"]),
                start_date=a["start_date"],
                end_date=a["end_date"],
            )
            total_asg += 1
    print(f"Seeded generated assignments ✅ ({total_asg})")


def _sanity_report(neo: Neo4jClient) -> None:
    q = """
    MATCH (p:Person)
    OPTIONAL MATCH (p)-[:HAS_SKILL]->(s:Skill)
    OPTIONAL MATCH (p)-[:ASSIGNED_TO]->(pr:Project)
    RETURN
      count(DISTINCT p) AS persons,
      count(DISTINCT s) AS skills,
      count(DISTINCT pr) AS assigned_projects
    """
    rows = neo.execute(q, readonly=True)
    print("Sanity:", rows[0] if rows else rows)

    q2 = """
    MATCH (r:RFP)
    OPTIONAL MATCH (r)-[:NEEDS_SKILL]->(s:Skill)
    RETURN count(DISTINCT r) AS rfp_count, collect(DISTINCT s.name_norm) AS rfp_skills
    """
    rows2 = neo.execute(q2, readonly=True)
    print("RFP:", rows2[0] if rows2 else rows2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--generated",
        action="store_true",
        help="Seed generated fixtures from data/fixtures/generated (default behavior)",
    )
    args = ap.parse_args()

    cfg = Neo4jConfig.from_env()
    with Neo4jClient(cfg) as neo:
        if not neo.ping():
            raise RuntimeError("Neo4j ping failed. Check connection/env vars.")
        print("Connected to Neo4j ✅")

        seed_generated(neo)
        _sanity_report(neo)
        print("Done ✅")


if __name__ == "__main__":
    main()
