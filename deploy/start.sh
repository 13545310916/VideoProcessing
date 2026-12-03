#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."

if [ ! -f config.toml ]; then
  cp config.example.toml config.toml
fi

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_HUB_DISABLE_XET=1

FFMPEG_BIN="$(python3 -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())' 2>/dev/null || true)"
if [ -n "$FFMPEG_BIN" ] && [ -x "$FFMPEG_BIN" ]; then
  mkdir -p /tmp/mpt-bin
  ln -sf "$FFMPEG_BIN" /tmp/mpt-bin/ffmpeg
  export PATH="/tmp/mpt-bin:$PATH"
fi

python3 -m streamlit run webui/Main.py \
  --server.address=0.0.0.0 \
  --server.port="${WEBUI_PORT:-8501}" \
  --server.enableCORS=True \
  --browser.gatherUsageStats=False \
  --client.toolbarMode=minimal \
  --logger.hideWelcomeMessage=True \
  --server.showEmailPrompt=False &

python3 main.py
