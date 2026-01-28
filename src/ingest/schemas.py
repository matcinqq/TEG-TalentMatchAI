from __future__ import annotations

from typing import List, Optional, Literal
from pydantic import BaseModel, Field, field_validator


Seniority = Literal["junior", "mid", "senior", "staff", "principal"]
SkillLevel = Literal["basic", "beginner", "intermediate", "mid", "advanced", "expert"]


class PersonIn(BaseModel):
    # person_id opcjonalny: jeśli nie ma, wygenerujesz go w pipeline (np. hash/slug)
    person_id: Optional[str] = None

    name: str
    seniority: Optional[Seniority] = None
    location: Optional[str] = None  # "PL", "DE", "Remote", etc.

    rate_min: Optional[float] = None
    rate_max: Optional[float] = None

    @field_validator("location")
    @classmethod
    def normalize_location(cls, v: Optional[str]) -> Optional[str]:
        if not v:
            return v
        vv = v.strip()
        if vv.lower() in {"pl", "poland"}:
            return "PL"
        if vv.lower() in {"de", "germany"}:
            return "DE"
        if vv.lower() in {"remote"}:
            return "remote"
        return vv


class SkillIn(BaseModel):
    name: str
    level: Optional[SkillLevel] = None
    years: Optional[float] = None


class ProjectIn(BaseModel):
    project_id: Optional[str] = None
    name: str
    client: Optional[str] = None
    domain: Optional[str] = None
    role: Optional[str] = None

    # pozwalamy na "YYYY-MM" albo "YYYY-MM-DD"
    start_date: Optional[str] = None
    end_date: Optional[str] = None

    tech_stack: Optional[List[str]] = None


class CVJson(BaseModel):
    person: PersonIn
    skills: List[SkillIn] = Field(default_factory=list)
    projects: List[ProjectIn] = Field(default_factory=list)


class RfpIn(BaseModel):
    rfp_id: Optional[str] = None
    title: str
    client: Optional[str] = None
    status: Optional[str] = None

    # "YYYY-MM-DD"
    start_date: Optional[str] = None
    end_date: Optional[str] = None


class RfpRequirementIn(BaseModel):
    skill: str
    priority: Literal["required", "nice_to_have"] = "required"
    min_years: Optional[float] = None
    level: Optional[SkillLevel] = None
    count: Optional[int] = None


class RFPJson(BaseModel):
    rfp: RfpIn
    requirements: List[RfpRequirementIn] = Field(default_factory=list)
