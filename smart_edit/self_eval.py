"""Lightweight post-render checks inspired by video-use self-evaluation."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

from .analyze import probe_duration


def evaluate(output: Path, audio_path: Path, edl: list[dict[str, Any]], srt_path: Path) -> dict[str, Any]:
    video_duration = probe_duration(output)
    audio_duration = probe_duration(audio_path)
    srt_count = 0
    if srt_path.exists():
        srt_count = len(re.findall(r"\d{2}:\d{2}:\d{2},\d{3} -->", srt_path.read_text(encoding="utf-8")))

    black_seconds = 0.0
    result = subprocess.run(
        [
            "ffmpeg", "-i", str(output),
            "-vf", "blackdetect=d=0.25:pix_th=0.10",
            "-an", "-f", "null", "-",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    for match in re.finditer(r"black_start:(\d+\.\d+).*?black_duration:(\d+\.\d+)", result.stderr):
        black_seconds += float(match.group(2))

    duration_delta = abs(video_duration - audio_duration)
    checks = {
        "video_duration": video_duration,
        "audio_duration": audio_duration,
        "duration_delta_ok": duration_delta <= max(2.0, audio_duration * 0.08),
        "shot_count_ok": len(edl) >= 3,
        "subtitle_count_ok": srt_count >= max(1, len(edl) - 2),
        "black_frame_ok": black_seconds < 1.5,
    }
    checks["passed"] = all(
        value for key, value in checks.items() if key.endswith("_ok")
    )
    return checks
