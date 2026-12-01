#!/usr/bin/env bash
# Open this RAG project as an app in your browser (macOS / Linux).
cd "$(dirname "$0")"
[ -f .venv/bin/activate ] && source .venv/bin/activate
export HF_HUB_DISABLE_XET=1
exec python -m streamlit run app.py
