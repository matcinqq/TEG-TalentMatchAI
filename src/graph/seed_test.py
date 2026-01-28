from src.graph.neo4j_client import Neo4jClient, Neo4jConfig
from src.graph.upsert import (
    PersonUpsert, ProjectUpsert, RfpUpsert,
    upsert_person, upsert_project, upsert_rfp,
    link_person_skill, link_worked_on, link_assigned_to, link_rfp_skill_direct
)

def main():
    cfg = Neo4jConfig.from_env()
    with Neo4jClient(cfg) as neo:
        assert neo.ping()

        upsert_person(neo, PersonUpsert(
            person_id="p_001", name="Jan Kowalski", seniority="senior",
            location="PL", timezone="Europe/Warsaw", rate_min=80, rate_max=120
        ))

        upsert_project(neo, ProjectUpsert(
            project_id="proj_001", name="Fintech Platform", client="Bank X", domain="fintech"
        ))

        link_person_skill(neo, person_id="p_001", skill_name_raw="Python", level="expert", years=6)
        link_person_skill(neo, person_id="p_001", skill_name_raw="AWS", level="advanced", years=4)

        link_worked_on(neo, person_id="p_001", project_id="proj_001",
                       role="Backend Developer", start_date="2022-01-01", end_date="2023-06-30")

        link_assigned_to(neo, person_id="p_001", project_id="proj_001",
                         allocation=0.5, start_date="2025-10-01", end_date="2025-12-31")

        upsert_rfp(neo, RfpUpsert(
            rfp_id="rfp_001", title="Backend Augmentation", client="Client Y",
            start_date="2026-01-15", end_date="2026-03-31", status="open"
        ))

        link_rfp_skill_direct(neo, rfp_id="rfp_001", skill_name_raw="Python",
                              priority="required", min_years=3, level="advanced", count=2)

        print("Seed OK ✅")

if __name__ == "__main__":
    main()
