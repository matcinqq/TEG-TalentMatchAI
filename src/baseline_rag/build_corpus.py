from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class DocChunk:
    doc_id: str
    source_type: str  # "cv" | "rfp" | "assignment"
    source_path: str
    chunk_id: str
    text: str


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _cv_to_text(payload: Dict[str, Any]) -> str:
    p = payload.get("person", {})
    skills = payload.get("skills", [])
    projects = payload.get("projects", [])

    lines: List[str] = []
    lines.append(
        f"PERSON: {p.get('name')} ({p.get('person_id')}), seniority={p.get('seniority')}, location={p.get('location')}"
    )
    lines.append(f"RATES: min={p.get('rate_min')} max={p.get('rate_max')}")
    lines.append("SKILLS:")
    for s in skills:
        lines.append(f"- {s.get('name')} level={s.get('level')} years={s.get('years')}")
    lines.append("PROJECTS:")
    for pr in projects:
        lines.append(
            f"- {pr.get('name')} ({pr.get('project_id')}), domain={pr.get('domain')}, client={pr.get('client')}, "
            f"role={pr.get('role')}, {pr.get('start_date')}..{pr.get('end_date')}"
        )
    return "\n".join(lines)


def _rfp_to_text(payload: Dict[str, Any]) -> str:
    r = payload.get("rfp", {})
    reqs = payload.get("requirements", [])
    lines: List[str] = []
    lines.append(
        f"RFP: {r.get('title')} ({r.get('rfp_id')}), client={r.get('client')}, "
        f"window={r.get('start_date')}..{r.get('end_date')}, status={r.get('status')}"
    )
    lines.append("REQUIREMENTS:")
    for req in reqs:
        lines.append(
            f"- skill={req.get('skill')} priority={req.get('priority')} min_years={req.get('min_years')} "
            f"level={req.get('level')} count={req.get('count')}"
        )
    return "\n".join(lines)


def _assignments_to_lines(payload: Dict[str, Any]) -> List[str]:
    """
    Expected schema:
      {"assignments":[{"person_id","project_id","allocation","start_date","end_date", ...}, ...]}
    Returns one FULL line per assignment (never cut mid-line).
    """
    lines: List[str] = []
    for a in payload.get("assignments", []):
        person_id = a.get("person_id")
        project_id = a.get("project_id")
        alloc = a.get("allocation")
        start = a.get("start_date")
        end = a.get("end_date")

        if not person_id or alloc is None or not start or not end:
            continue

        lines.append(
            f"- person_id={person_id} project_id={project_id} allocation_fte={alloc} window={start}..{end}"
        )
    return lines


def chunk_text(text: str, max_chars: int = 800, overlap: int = 120) -> List[str]:
    text = text.strip()
    if len(text) <= max_chars:
        return [text]

    chunks: List[str] = []
    i = 0
    while i < len(text):
        j = min(i + max_chars, len(text))
        chunk = text[i:j].strip()
        if chunk:
            chunks.append(chunk)
        if j == len(text):
            break
        i = max(0, j - overlap)
    return chunks


def _chunk_assignment_lines(lines: List[str], *, per_chunk: int = 25) -> List[str]:
    """
    Chunk assignments by RECORD count (not by chars).
    Each chunk is a self-contained ledger segment.
    """
    if not lines:
        return []

    header = "ASSIGNMENTS (FTE allocations):"
    out: List[str] = []
    for i in range(0, len(lines), per_chunk):
        block = lines[i : i + per_chunk]
        out.append("\n".join([header, *block]))
    return out


def build_corpus(fixtures_dir: Path) -> List[DocChunk]:
    """
    Recursively includes:
      - cv_*.json
      - rfp_*.json
      - assignments_*.json
    under fixtures_dir (including generated/).
    """
    fixtures_dir = Path(fixtures_dir)
    chunks: List[DocChunk] = []

    cv_files = sorted(fixtures_dir.rglob("cv_*.json"))
    rfp_files = sorted(fixtures_dir.rglob("rfp_*.json"))
    asg_files = sorted(fixtures_dir.rglob("assignments_*.json"))

    # ---- CV ----
    for cv_path in cv_files:
        try:
            payload = _load_json(cv_path)
        except Exception:
            continue

        person = payload.get("person") or {}
        person_id = person.get("person_id")
        if not person_id:
            continue

        full = _cv_to_text(payload)
        for idx, ch in enumerate(chunk_text(full)):
            chunks.append(
                DocChunk(
                    doc_id=person_id,
                    source_type="cv",
                    source_path=str(cv_path),
                    chunk_id=f"cv:{cv_path.stem}:{idx}",
                    text=ch,
                )
            )

    # ---- RFP ----
    for rfp_path in rfp_files:
        try:
            payload = _load_json(rfp_path)
        except Exception:
            continue

        rfp = payload.get("rfp") or {}
        rfp_id = rfp.get("rfp_id")
        if not rfp_id:
            continue

        full = _rfp_to_text(payload)
        for idx, ch in enumerate(chunk_text(full)):
            chunks.append(
                DocChunk(
                    doc_id=rfp_id,
                    source_type="rfp",
                    source_path=str(rfp_path),
                    chunk_id=f"rfp:{rfp_path.stem}:{idx}",
                    text=ch,
                )
            )

    # ---- ASSIGNMENTS / FTE ----
    for asg_path in asg_files:
        try:
            payload = _load_json(asg_path)
        except Exception:
            continue

        lines = _assignments_to_lines(payload)
        ledger_chunks = _chunk_assignment_lines(lines, per_chunk=25)
        if not ledger_chunks:
            continue

        doc_id = asg_path.stem  # assignments_001 / assignments_gen_001
        for idx, ch in enumerate(ledger_chunks):
            chunks.append(
                DocChunk(
                    doc_id=doc_id,
                    source_type="assignment",
                    source_path=str(asg_path),
                    chunk_id=f"assignment:{asg_path.stem}:{idx}",
                    text=ch,
                )
            )

    return chunks
