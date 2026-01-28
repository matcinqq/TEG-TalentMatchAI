from __future__ import annotations

import json
from pathlib import Path

from src.baseline_rag.index import build_index
from src.baseline_rag.answer import rag_answer


def main() -> None:
    index_dir = Path("data/rag_index")
    fixtures_dir = Path("data/fixtures")

    if not (index_dir / "embeddings.npy").exists():
        print("Index not found — building index from fixtures...")
        summary = build_index(fixtures_dir=fixtures_dir, out_dir=index_dir)
        print("Index built:", summary)

    print("Baseline RAG CLI ✅  (type 'exit' to quit)")
    while True:
        q = input("> ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            break

        out = rag_answer(q, index_dir=index_dir, top_k=5)
        print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
