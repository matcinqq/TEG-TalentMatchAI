from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from src.ingest.azure_chat import AzureChatClient
from src.ingest.llm_json import llm_extract_to_model
from src.ingest.pdf_text import extract_text_from_pdf
from src.ingest.schemas import CVJson


CV_SYSTEM = """You extract structured data from CVs.
Return ONLY a valid JSON object. No markdown, no comments, no extra text.

Schema (JSON):
{
  "person": {
    "person_id": null,
    "name": "Full Name",
    "seniority": "junior|mid|senior|staff|principal|null",
    "location": "PL|DE|remote|...|null",
    "rate_min": number|null,
    "rate_max": number|null
  },
  "skills": [
    {"name": "Python", "level": "basic|beginner|intermediate|mid|advanced|expert|null", "years": number|null}
  ],
  "projects": [
    {
      "project_id": null,
      "name": "Project name",
      "client": "Client or industry|null",
      "domain": "fintech|banking|ecommerce|...|null",
      "role": "Role|null",
      "start_date": "YYYY-MM or YYYY-MM-DD|null",
      "end_date": "YYYY-MM or YYYY-MM-DD|null",
      "tech_stack": ["Python","AWS"]|null
    }
  ]
}

Rules:
- Infer seniority if clearly stated (e.g., "Senior Backend Engineer" -> "senior"), else null.
- Rate: extract hourly rate min/max if present. If a range like "110–130 EUR/h", set rate_min=110, rate_max=130.
- Skill names should be canonical (e.g., "Amazon Web Services" -> "AWS").
- If you are unsure, set field to null rather than guessing.
"""


def cv_pdf_to_json(pdf_path: str | Path, *, max_pages: Optional[int] = None) -> CVJson:
    text = extract_text_from_pdf(pdf_path, max_pages=max_pages)
    chat = AzureChatClient()

    user = f"""Extract CV data from the following text:

--- CV TEXT START ---
{text}
--- CV TEXT END ---
"""
    cv = llm_extract_to_model(chat, system=CV_SYSTEM, user=user, model_cls=CVJson)
    return cv


def save_cv_json(cv: CVJson, out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(cv.model_dump(), f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-pages", type=int, default=None)
    args = ap.parse_args()

    cv = cv_pdf_to_json(args.pdf, max_pages=args.max_pages)
    save_cv_json(cv, args.out)
    print(f"Saved: {args.out}")
