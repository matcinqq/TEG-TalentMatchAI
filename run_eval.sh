#!/usr/bin/env bash
set -e

echo "TalentMatch: eval"

if [ -d ".venv" ]; then
  source .venv/bin/activate
fi

export PYTHONPATH="$(pwd)"

python3 -m src.generate_dataset
python3 -m src.seed_from_fixtures
python3 -m src.baseline_rag.index
python3 -m eval.compare_rag_vs_graphrag
