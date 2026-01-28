#!/usr/bin/env bash
set -e

echo "TalentMatch: run"

echo "[1/5] Activating virtual environment (if exists)"
if [ -d ".venv" ]; then
  source .venv/bin/activate
fi

echo "[2/5] Generating dataset"
python3 -m src.generate_dataset

echo "[3/5] Seeding Neo4j from generated fixtures"
python3 -m src.seed_from_fixtures

echo "[4/5] Building baseline RAG index"
python3 -m src.baseline_rag.index

echo "[5/5] Starting Streamlit app"
echo "Open browser at: http://localhost:8501"
PYTHONPATH="$(pwd)" streamlit run src/app/streamlit_app.py
