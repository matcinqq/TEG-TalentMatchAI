from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

from .neo4j_client import Neo4jClient


# ---------------------------
# Helpers
# ---------------------------

def norm_skill(name: str) -> str:
    """
    Minimal normalization: lowercase + trim + collapse whitespace.
    Extend with synonym mapping later (skills.yml).
    """
    if not name:
        return ""
    return " ".join(name.strip().lower().split())


def _date_or_none(date_str: Optional[str]) -> Optional[str]:
    """
    Neo4j date("YYYY-MM-DD") expects ISO date string.
    We'll pass the string and use date($param) in Cypher.
    """
    if not date_str:
        return None
    return date_str


# ---------------------------
# Upsert DTOs (optional, convenient)
# ---------------------------

@dataclass
class PersonUpsert:
    person_id: str
    name: Optional[str] = None
    seniority: Optional[str] = None
    location: Optional[str] = None
    timezone: Optional[str] = None
    rate_min: Optional[float] = None
    rate_max: Optional[float] = None


@dataclass
class SkillUpsert:
    name_raw: str
    category: Optional[str] = None


@dataclass
class ProjectUpsert:
    project_id: str
    name: Optional[str] = None
    client: Optional[str] = None
    domain: Optional[str] = None


@dataclass
class RfpUpsert:
    rfp_id: str
    title: Optional[str] = None
    client: Optional[str] = None
    start_date: Optional[str] = None   # YYYY-MM-DD
    end_date: Optional[str] = None     # YYYY-MM-DD
    status: Optional[str] = None       # open/closed/won/lost


# ---------------------------
# Core Upserts
# ---------------------------

def upsert_person(neo: Neo4jClient, person: PersonUpsert) -> None:
    cypher = """
    MERGE (p:Person {person_id: $person_id})
    ON CREATE SET
      p.created_at = datetime(),
      p.updated_at = datetime()
    ON MATCH SET
      p.updated_at = datetime()
    SET
      p.name = coalesce($name, p.name),
      p.seniority = coalesce($seniority, p.seniority),
      p.location = coalesce($location, p.location),
      p.timezone = coalesce($timezone, p.timezone),
      p.rate_min = coalesce($rate_min, p.rate_min),
      p.rate_max = coalesce($rate_max, p.rate_max)
    RETURN p.person_id AS person_id
    """
    neo.execute(
        cypher,
        {
            "person_id": person.person_id,
            "name": person.name,
            "seniority": person.seniority,
            "location": person.location,
            "timezone": person.timezone,
            "rate_min": person.rate_min,
            "rate_max": person.rate_max,
        },
        readonly=False,
    )


def upsert_skill(neo: Neo4jClient, skill: SkillUpsert) -> Dict[str, Any]:
    name_norm = norm_skill(skill.name_raw)
    if not name_norm:
        raise ValueError("Skill name is empty after normalization.")

    cypher = """
    MERGE (s:Skill {name_norm: $name_norm})
    ON CREATE SET
      s.created_at = datetime(),
      s.updated_at = datetime(),
      s.name_raw = $name_raw
    ON MATCH SET
      s.updated_at = datetime(),
      s.name_raw = coalesce(s.name_raw, $name_raw)
    SET
      s.category = coalesce($category, s.category)
    RETURN s.name_norm AS name_norm, s.name_raw AS name_raw
    """
    rows = neo.execute(
        cypher,
        {
            "name_norm": name_norm,
            "name_raw": skill.name_raw,
            "category": skill.category,
        },
        readonly=False,
    )
    return rows[0] if rows else {"name_norm": name_norm, "name_raw": skill.name_raw}


def upsert_project(neo: Neo4jClient, project: ProjectUpsert) -> None:
    cypher = """
    MERGE (pr:Project {project_id: $project_id})
    ON CREATE SET
      pr.created_at = datetime(),
      pr.updated_at = datetime()
    ON MATCH SET
      pr.updated_at = datetime()
    SET
      pr.name = coalesce($name, pr.name),
      pr.client = coalesce($client, pr.client),
      pr.domain = coalesce($domain, pr.domain)
    RETURN pr.project_id AS project_id
    """
    neo.execute(
        cypher,
        {
            "project_id": project.project_id,
            "name": project.name,
            "client": project.client,
            "domain": project.domain,
        },
        readonly=False,
    )


def upsert_rfp(neo: Neo4jClient, rfp: RfpUpsert) -> None:
    cypher = """
    MERGE (r:RFP {rfp_id: $rfp_id})
    ON CREATE SET
      r.created_at = datetime(),
      r.updated_at = datetime()
    ON MATCH SET
      r.updated_at = datetime()
    SET
      r.title = coalesce($title, r.title),
      r.client = coalesce($client, r.client),
      r.status = coalesce($status, r.status),
      r.start_date = CASE WHEN $start_date IS NULL THEN r.start_date ELSE date($start_date) END,
      r.end_date   = CASE WHEN $end_date   IS NULL THEN r.end_date   ELSE date($end_date)   END
    RETURN r.rfp_id AS rfp_id
    """
    neo.execute(
        cypher,
        {
            "rfp_id": rfp.rfp_id,
            "title": rfp.title,
            "client": rfp.client,
            "status": rfp.status,
            "start_date": _date_or_none(rfp.start_date),
            "end_date": _date_or_none(rfp.end_date),
        },
        readonly=False,
    )


# ---------------------------
# Relationship upserts
# ---------------------------

def link_person_skill(
    neo: Neo4jClient,
    *,
    person_id: str,
    skill_name_raw: str,
    level: Optional[str] = None,
    years: Optional[float] = None,
    last_used_year: Optional[int] = None,
    category: Optional[str] = None,
) -> None:
    # Ensure skill exists
    skill_row = upsert_skill(neo, SkillUpsert(name_raw=skill_name_raw, category=category))
    name_norm = skill_row["name_norm"]

    cypher = """
    MATCH (p:Person {person_id: $person_id})
    MATCH (s:Skill {name_norm: $name_norm})
    MERGE (p)-[r:HAS_SKILL]->(s)
    ON CREATE SET r.created_at = datetime()
    SET
      r.updated_at = datetime(),
      r.level = coalesce($level, r.level),
      r.years = coalesce($years, r.years),
      r.last_used_year = coalesce($last_used_year, r.last_used_year)
    RETURN p.person_id AS person_id, s.name_norm AS skill
    """
    neo.execute(
        cypher,
        {
            "person_id": person_id,
            "name_norm": name_norm,
            "level": level,
            "years": years,
            "last_used_year": last_used_year,
        },
        readonly=False,
    )


def link_worked_on(
    neo: Neo4jClient,
    *,
    person_id: str,
    project_id: str,
    role: Optional[str] = None,
    start_date: Optional[str] = None,  # YYYY-MM-DD
    end_date: Optional[str] = None,    # YYYY-MM-DD
    description: Optional[str] = None,
) -> None:
    cypher = """
    MATCH (p:Person {person_id: $person_id})
    MATCH (pr:Project {project_id: $project_id})
    MERGE (p)-[r:WORKED_ON {project_id: $project_id}]->(pr)
    ON CREATE SET r.created_at = datetime()
    SET
      r.updated_at = datetime(),
      r.role = coalesce($role, r.role),
      r.description = coalesce($description, r.description),
      r.start_date = CASE WHEN $start_date IS NULL THEN r.start_date ELSE date($start_date) END,
      r.end_date   = CASE WHEN $end_date   IS NULL THEN r.end_date   ELSE date($end_date)   END
    RETURN p.person_id AS person_id, pr.project_id AS project_id
    """
    neo.execute(
        cypher,
        {
            "person_id": person_id,
            "project_id": project_id,
            "role": role,
            "description": description,
            "start_date": _date_or_none(start_date),
            "end_date": _date_or_none(end_date),
        },
        readonly=False,
    )


def link_assigned_to(
    neo: Neo4jClient,
    *,
    person_id: str,
    project_id: str,
    allocation: float,
    start_date: str,  # YYYY-MM-DD (required)
    end_date: str,    # YYYY-MM-DD (required)
) -> None:
    if allocation < 0 or allocation > 1.0:
        raise ValueError("allocation must be in range [0.0, 1.0]")

    cypher = """
    MATCH (p:Person {person_id: $person_id})
    MATCH (pr:Project {project_id: $project_id})
    MERGE (p)-[r:ASSIGNED_TO {project_id: $project_id, start_date: date($start_date), end_date: date($end_date)}]->(pr)
    ON CREATE SET r.created_at = datetime()
    SET
      r.updated_at = datetime(),
      r.allocation = $allocation
    RETURN p.person_id AS person_id, pr.project_id AS project_id
    """
    neo.execute(
        cypher,
        {
            "person_id": person_id,
            "project_id": project_id,
            "allocation": allocation,
            "start_date": start_date,
            "end_date": end_date,
        },
        readonly=False,
    )


def link_rfp_skill_direct(
    neo: Neo4jClient,
    *,
    rfp_id: str,
    skill_name_raw: str,
    priority: str = "required",      # required/nice_to_have
    min_years: Optional[float] = None,
    level: Optional[str] = None,
    count: Optional[int] = None,
    category: Optional[str] = None,
) -> None:
    # Ensure skill exists
    skill_row = upsert_skill(neo, SkillUpsert(name_raw=skill_name_raw, category=category))
    name_norm = skill_row["name_norm"]

    cypher = """
    MATCH (r:RFP {rfp_id: $rfp_id})
    MATCH (s:Skill {name_norm: $name_norm})
    MERGE (r)-[rel:NEEDS_SKILL]->(s)
    ON CREATE SET rel.created_at = datetime()
    SET
      rel.updated_at = datetime(),
      rel.priority = coalesce($priority, rel.priority),
      rel.min_years = coalesce($min_years, rel.min_years),
      rel.level = coalesce($level, rel.level),
      rel.count = coalesce($count, rel.count)
    RETURN r.rfp_id AS rfp_id, s.name_norm AS skill
    """
    neo.execute(
        cypher,
        {
            "rfp_id": rfp_id,
            "name_norm": name_norm,
            "priority": priority,
            "min_years": min_years,
            "level": level,
            "count": count,
        },
        readonly=False,
    )

# ---------------------------
# Payload adapters (ingest -> graph)
# ---------------------------

import hashlib
import re
from typing import List


def _stable_id(prefix: str, *parts: Optional[str], length: int = 8) -> str:
    """
    Generate stable deterministic ID from given parts.
    Example: _stable_id("p", "John Kowalski", "PL") -> "p_a1b2c3d4"
    """
    base = "|".join([p.strip().lower() for p in parts if p and p.strip()])
    if not base:
        # fallback to random-ish but deterministic constant
        base = "unknown"
    h = hashlib.sha256(base.encode("utf-8")).hexdigest()[:length]
    return f"{prefix}_{h}"


def _normalize_level(level: Optional[str]) -> Optional[str]:
    if not level:
        return None
    v = level.strip().lower()
    # map common synonyms
    mapping = {
        "beginner": "basic",
        "junior": "basic",
        "intermediate": "intermediate",
        "mid": "intermediate",
        "advanced": "advanced",
        "expert": "expert",
    }
    return mapping.get(v, v)


def _normalize_seniority(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    v = s.strip().lower()
    mapping = {
        "jr": "junior",
        "junior": "junior",
        "mid": "mid",
        "middle": "mid",
        "senior": "senior",
        "staff": "staff",
        "principal": "principal",
    }
    return mapping.get(v, v)


def _coerce_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except Exception:
        return None


def _coerce_int(x: Any) -> Optional[int]:
    if x is None:
        return None
    try:
        return int(x)
    except Exception:
        return None


def _ym_to_ymd(date_str: Optional[str]) -> Optional[str]:
    """
    Allow ingest to provide YYYY-MM and convert to YYYY-MM-01 for Neo4j date().
    If already YYYY-MM-DD, keep.
    """
    if not date_str:
        return None
    s = date_str.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", s):
        return s
    if re.fullmatch(r"\d{4}-\d{2}", s):
        return s + "-01"
    # unknown format -> do not set
    return None


def upsert_cv_payload(neo: Neo4jClient, payload: Dict[str, Any]) -> str:
    """
    Payload format (from ingest schemas):
      {
        "person": {...},
        "skills": [...],
        "projects": [...]
      }

    Returns: person_id used in graph.
    """
    person = payload.get("person") or {}
    name = person.get("name")
    if not name:
        raise ValueError("CV payload missing person.name")

    person_id = person.get("person_id") or _stable_id("p", str(name), str(person.get("location") or ""))
    seniority = _normalize_seniority(person.get("seniority"))
    location = person.get("location")
    rate_min = _coerce_float(person.get("rate_min"))
    rate_max = _coerce_float(person.get("rate_max"))

    upsert_person(
        neo,
        PersonUpsert(
            person_id=person_id,
            name=name,
            seniority=seniority,
            location=location,
            timezone=person.get("timezone"),
            rate_min=rate_min,
            rate_max=rate_max,
        ),
    )

    # Skills
    for s in (payload.get("skills") or []):
        skill_name = (s or {}).get("name")
        if not skill_name:
            continue
        link_person_skill(
            neo,
            person_id=person_id,
            skill_name_raw=skill_name,
            level=_normalize_level((s or {}).get("level")),
            years=_coerce_float((s or {}).get("years")),
            last_used_year=_coerce_int((s or {}).get("last_used_year")),
            category=(s or {}).get("category"),
        )

    # Projects (optional, but nice for reasoning)
    for pr in (payload.get("projects") or []):
        pr = pr or {}
        pr_name = pr.get("name")
        if not pr_name:
            continue

        project_id = pr.get("project_id") or _stable_id("proj", str(pr_name), str(pr.get("client") or ""))
        upsert_project(
            neo,
            ProjectUpsert(
                project_id=project_id,
                name=pr_name,
                client=pr.get("client"),
                domain=pr.get("domain"),
            ),
        )

        link_worked_on(
            neo,
            person_id=person_id,
            project_id=project_id,
            role=pr.get("role"),
            start_date=_ym_to_ymd(pr.get("start_date")),
            end_date=_ym_to_ymd(pr.get("end_date")),
            description=pr.get("description"),
        )

    return person_id


def upsert_rfp_payload(neo: Neo4jClient, payload: Dict[str, Any]) -> str:
    """
    Payload format (from ingest schemas):
      {
        "rfp": {...},
        "requirements": [...]
      }

    Returns: rfp_id used in graph.
    """
    rfp = payload.get("rfp") or {}
    title = rfp.get("title")
    if not title:
        raise ValueError("RFP payload missing rfp.title")

    rfp_id = rfp.get("rfp_id") or _stable_id("rfp", str(title), str(rfp.get("client") or ""))
    upsert_rfp(
        neo,
        RfpUpsert(
            rfp_id=rfp_id,
            title=title,
            client=rfp.get("client"),
            status=rfp.get("status"),
            start_date=_ym_to_ymd(rfp.get("start_date")),
            end_date=_ym_to_ymd(rfp.get("end_date")),
        ),
    )

    for req in (payload.get("requirements") or []):
        req = req or {}
        skill = req.get("skill")
        if not skill:
            continue
        priority = (req.get("priority") or "required").strip().lower()
        if priority not in {"required", "nice_to_have"}:
            priority = "required"

        link_rfp_skill_direct(
            neo,
            rfp_id=rfp_id,
            skill_name_raw=skill,
            priority=priority,
            min_years=_coerce_float(req.get("min_years")),
            level=_normalize_level(req.get("level")),
            count=_coerce_int(req.get("count")),
            category=req.get("category"),
        )

    return rfp_id
