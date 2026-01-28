from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple


SEED = 1337


SKILLS = [
    "Python", "FastAPI", "Django",
    "AWS", "Terraform", "Docker", "Kubernetes",
    "PostgreSQL", "Redis",
    "React", "TypeScript",
    "Java", "Spring",
    "Azure", "Databricks",
]

DOMAINS = ["fintech", "banking", "ecommerce", "healthcare", "telecom", "energy", "gov"]
CLIENTS = ["FinTech EU", "Retail Corp", "Bank Group", "Health SaaS", "Telco One", "EnergyCo", "Public Sector"]
LOCATIONS = ["PL", "DE", "remote"]


def _rand_name(rng: random.Random) -> str:
    first = ["Jan", "Piotr", "Kamil", "Tomasz", "Marek", "Anna", "Katarzyna", "Zuzanna", "Julia", "Alicja"]
    last = ["Kowalski", "Nowak", "Wiśniewski", "Wójcik", "Kowalczyk", "Kamińska", "Zieliński", "Szymański"]
    return f"{rng.choice(first)} {rng.choice(last)}"


def _seniority(rng: random.Random) -> str:
    # skew towards mid/senior
    r = rng.random()
    if r < 0.15:
        return "junior"
    if r < 0.55:
        return "mid"
    if r < 0.90:
        return "senior"
    return "staff"


def _rates_for(seniority: str) -> Tuple[int, int]:
    if seniority == "junior":
        return (35, 55)
    if seniority == "mid":
        return (55, 90)
    if seniority == "senior":
        return (90, 140)
    return (130, 190)  # staff


def _pick_skills(rng: random.Random, seniority: str) -> List[Dict[str, Any]]:
    # core skills probability
    base_count = {"junior": 5, "mid": 7, "senior": 9, "staff": 10}[seniority]
    chosen = rng.sample(SKILLS, k=min(base_count, len(SKILLS)))

    out = []
    for s in chosen:
        years = None
        level = None
        if seniority == "junior":
            years = round(rng.uniform(0.5, 2.0), 1)
            level = rng.choice(["basic", "intermediate"])
        elif seniority == "mid":
            years = round(rng.uniform(2.0, 5.0), 1)
            level = rng.choice(["intermediate", "advanced"])
        elif seniority == "senior":
            years = round(rng.uniform(4.0, 9.0), 1)
            level = rng.choice(["advanced", "expert"])
        else:
            years = round(rng.uniform(7.0, 12.0), 1)
            level = "expert"

        out.append({"name": s, "level": level, "years": years})
    return out


def _date_str(d: date) -> str:
    return d.isoformat()


def _make_projects(rng: random.Random, person_id: str) -> List[Dict[str, Any]]:
    n = rng.randint(1, 3)
    projects = []
    # older projects: 2020-2024
    start = date(2020, 1, 1) + timedelta(days=rng.randint(0, 365))
    for i in range(n):
        dur_months = rng.randint(6, 18)
        end = start + timedelta(days=dur_months * 30)
        projects.append(
            {
                "project_id": f"proj_{person_id}_{i+1:02d}",
                "name": f"Project {person_id.upper()}-{i+1}",
                "client": rng.choice(CLIENTS),
                "domain": rng.choice(DOMAINS),
                "role": rng.choice(["Backend Engineer", "Fullstack Engineer", "Data Engineer", "DevOps Engineer"]),
                "start_date": _date_str(start),
                "end_date": _date_str(end),
                "description": "Generated project experience.",
            }
        )
        start = end + timedelta(days=rng.randint(20, 90))
    return projects


def _make_people(rng: random.Random, n_people: int) -> List[Dict[str, Any]]:
    people = []
    for i in range(1, n_people + 1):
        person_id = f"p_gen_{i:03d}"
        seniority = _seniority(rng)
        rmin, rmax = _rates_for(seniority)
        rate_min = int(rng.uniform(rmin, rmax - 10))
        rate_max = int(rng.uniform(rate_min + 10, rmax))

        payload = {
            "person": {
                "person_id": person_id,
                "name": _rand_name(rng),
                "seniority": seniority,
                "location": rng.choice(LOCATIONS),
                "rate_min": rate_min,
                "rate_max": rate_max,
            },
            "skills": _pick_skills(rng, seniority),
            "projects": _make_projects(rng, person_id),
        }
        people.append(payload)
    return people


def _make_rfps(rng: random.Random) -> List[Dict[str, Any]]:
    rfps = []

    rfps.append(
        {
            "rfp": {
                "rfp_id": "rfp_gen_001",
                "title": "Core Banking API",
                "client": "Bank Group",
                "status": "open",
                "start_date": "2026-01-15",
                "end_date": "2026-03-31",
            },
            "requirements": [
                {"skill": "Python", "priority": "required", "min_years": 4, "level": "advanced", "count": 2},
                {"skill": "AWS", "priority": "required", "min_years": 2, "level": "intermediate", "count": 2},
                {"skill": "PostgreSQL", "priority": "required", "min_years": 2, "level": "intermediate", "count": None},
            ],
        }
    )

    rfps.append(
        {
            "rfp": {
                "rfp_id": "rfp_gen_002",
                "title": "E-commerce Web Platform",
                "client": "Retail Corp",
                "status": "open",
                "start_date": "2026-02-01",
                "end_date": "2026-06-30",
            },
            "requirements": [
                {"skill": "React", "priority": "required", "min_years": 3, "level": "advanced", "count": 2},
                {"skill": "TypeScript", "priority": "required", "min_years": 2, "level": "intermediate", "count": 2},
                {"skill": "AWS", "priority": "nice_to_have", "min_years": None, "level": None, "count": None},
            ],
        }
    )

    rfps.append(
        {
            "rfp": {
                "rfp_id": "rfp_gen_003",
                "title": "Data Platform Modernization",
                "client": "FinTech EU",
                "status": "open",
                "start_date": "2026-01-01",
                "end_date": "2026-04-30",
            },
            "requirements": [
                {"skill": "Databricks", "priority": "required", "min_years": 2, "level": "intermediate", "count": 1},
                {"skill": "Azure", "priority": "required", "min_years": 2, "level": "intermediate", "count": 1},
                {"skill": "Python", "priority": "nice_to_have", "min_years": 2, "level": "intermediate", "count": None},
            ],
        }
    )

    return rfps


def _make_assignments(rng: random.Random, people: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Generates assignments that create overlaps in 2026-Q1.
    We'll create 5-8 projects and assign people partially.
    """
    projects = [f"proj_live_{i:02d}" for i in range(1, 9)]

    assignments = []
    for p in people:
        pid = p["person"]["person_id"]
        # ~65% people are assigned during 2026-Q1 partially or fully
        if rng.random() < 0.65:
            pr = rng.choice(projects)
            alloc = rng.choice([0.25, 0.5, 0.75, 1.0])
            # random window overlapping Jan-Mar 2026
            start = date(2026, 1, 1) + timedelta(days=rng.randint(0, 45))
            end = date(2026, 3, 31) - timedelta(days=rng.randint(0, 30))
            if end <= start:
                end = start + timedelta(days=30)

            assignments.append(
                {
                    "person_id": pid,
                    "project_id": pr,
                    "allocation": alloc,
                    "start_date": _date_str(start),
                    "end_date": _date_str(end),
                }
            )

        # ~15% people have second assignment (forces FTE math)
        if rng.random() < 0.15:
            pr = rng.choice(projects)
            alloc = rng.choice([0.25, 0.5])
            start = date(2026, 2, 1) + timedelta(days=rng.randint(0, 15))
            end = date(2026, 3, 31) - timedelta(days=rng.randint(0, 10))
            assignments.append(
                {
                    "person_id": pid,
                    "project_id": pr,
                    "allocation": alloc,
                    "start_date": _date_str(start),
                    "end_date": _date_str(end),
                }
            )

    return {"assignments": assignments}


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="data/fixtures/generated")
    ap.add_argument("--n-cv", type=int, default=50)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)

    people = _make_people(rng, args.n_cv)
    rfps = _make_rfps(rng)
    assignments = _make_assignments(rng, people)

    # Write CVs
    for i, cv in enumerate(people, start=1):
        _write_json(out_dir / f"cv_gen_{i:03d}.json", cv)

    # Write RFPs
    for i, rfp in enumerate(rfps, start=1):
        _write_json(out_dir / f"rfp_gen_{i:03d}.json", rfp)

    # Write assignments
    _write_json(out_dir / "assignments_gen_001.json", assignments)

    print(f"Generated {len(people)} CVs, {len(rfps)} RFPs, {len(assignments['assignments'])} assignments in {out_dir}")


if __name__ == "__main__":
    main()
