from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pathlib import Path
load_dotenv(dotenv_path=Path(__file__).resolve().parents[2] / ".env")


from src.ingest.cv_pdf_to_json import cv_pdf_to_json
from src.ingest.rfp_pdf_to_json import rfp_pdf_to_json
from src.graph.upsert import upsert_cv_payload, upsert_rfp_payload


# Optional: upsert to Neo4j
from src.graph.neo4j_client import Neo4jClient, Neo4jConfig


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--cv", type=str, default=None, help="Path to CV PDF")
    ap.add_argument("--rfp", type=str, default=None, help="Path to RFP PDF")
    ap.add_argument("--out", type=str, required=True, help="Output JSON path")
    ap.add_argument("--max-pages", type=int, default=None)
    ap.add_argument("--upsert", action="store_true", help="Upsert into Neo4j (requires upsert functions)")
    args = ap.parse_args()

    if (args.cv is None) == (args.rfp is None):
        raise SystemExit("Provide exactly one of --cv or --rfp")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.cv:
        cv = cv_pdf_to_json(args.cv, max_pages=args.max_pages)
        payload = cv.model_dump()
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"Saved CV JSON -> {out_path}")

        if args.upsert:
            # You'll need to implement these functions in src/graph/upsert.py
            from src.graph.upsert import upsert_cv_payload  # type: ignore

            cfg = Neo4jConfig.from_env()
            with Neo4jClient(cfg) as neo:
                upsert_cv_payload(neo, payload)
            print("Upserted into Neo4j ✅")

    else:
        rfp = rfp_pdf_to_json(args.rfp, max_pages=args.max_pages)
        payload = rfp.model_dump()
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"Saved RFP JSON -> {out_path}")

        if args.upsert:
            from src.graph.upsert import upsert_rfp_payload  # type: ignore

            cfg = Neo4jConfig.from_env()
            with Neo4jClient(cfg) as neo:
                upsert_rfp_payload(neo, payload)
            print("Upserted into Neo4j ✅")


if __name__ == "__main__":
    main()
