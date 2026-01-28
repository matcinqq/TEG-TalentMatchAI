from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from src.ingest.azure_chat import AzureChatClient
from src.ingest.llm_json import llm_extract_to_model
from src.ingest.pdf_text import extract_text_from_pdf
from src.ingest.schemas import RFPJson


RFP_SYSTEM = """You extract structured requirements from an RFP.
Return ONLY a valid JSON object. No markdown, no extra text.

Schema (JSON):
{
  "rfp": {
    "rfp_id": null,
    "title": "Short title",
    "client": "Client|null",
    "status": "open|draft|closed|null",
    "start_date": "YYYY-MM-DD|null",
    "end_date": "YYYY-MM-DD|null"
  },
  "requirements": [
    {
      "skill": "Python",
      "priority": "required|nice_to_have",
      "min_years": number|null,
      "level": "basic|beginner|intermediate|mid|advanced|expert|null",
      "count": integer|null
    }
  ]
}

Rules:
- Skills must be canonical (e.g., "Amazon Web Services" -> "AWS").
- If RFP mentions a team size or number of engineers, set count when clearly tied to a requirement.
- If dates aren't explicit, set them to null.
- Avoid guessing; use null when uncertain.
"""


def rfp_pdf_to_json(pdf_path: str | Path, *, max_pages: Optional[int] = None) -> RFPJson:
    text = extract_text_from_pdf(pdf_path, max_pages=max_pages)
    chat = AzureChatClient()

    user = f"""Extract RFP data from the following text:

--- RFP TEXT START ---
{text}
--- RFP TEXT END ---
"""
    rfp = llm_extract_to_model(chat, system=RFP_SYSTEM, user=user, model_cls=RFPJson)
    return rfp


def save_rfp_json(rfp: RFPJson, out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(rfp.model_dump(), f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-pages", type=int, default=None)
    args = ap.parse_args()

    rfp = rfp_pdf_to_json(args.pdf, max_pages=args.max_pages)
    save_rfp_json(rfp, args.out)
    print(f"Saved: {args.out}")
