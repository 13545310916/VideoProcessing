#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

if [ ! -f config.toml ]; then
  cp config.example.toml config.toml
fi

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

python3 -m streamlit run webui/Main.py \
  --server.address=0.0.0.0 \
  --server.port="${WEBUI_PORT:-8501}" \
  --server.enableCORS=True \
  --browser.gatherUsageStats=False \
  --client.toolbarMode=minimal \
  --logger.hideWelcomeMessage=True \
  --server.showEmailPrompt=False &

python3 main.py
