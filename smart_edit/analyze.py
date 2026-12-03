"""Analyze raw clips and propose candidate time windows for smart editing."""

from __future__ import annotations

import base64
import re
import subprocess
from pathlib import Path
from typing import Any

import requests
from PIL import Image, ImageChops, ImageFilter, ImageStat

VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".webm", ".flv"}


def probe_duration(path: Path) -> float:
    result = subprocess.run(
        ["ffmpeg", "-i", str(path)], capture_output=True, text=True, check=False
    )
    match = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
    if not match:
        return 0.0
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def extract_frames(path: Path, out_dir: Path, interval: float = 2.0) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("frame_*.jpg"):
        old.unlink()
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
            "-vf", f"fps=1/{interval},scale=320:-1",
            "-q:v", "5", str(out_dir / "frame_%03d.jpg"),
        ],
        check=True,
        capture_output=True,
    )
    return sorted(out_dir.glob("frame_*.jpg"))


def _frame_features(image_path: Path) -> dict[str, Any]:
    image = Image.open(image_path).convert("RGB")
    gray = image.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    small = image.resize((32, 32))
    return {
        "brightness": round(ImageStat.Stat(gray).mean[0], 2),
        "edge": round(ImageStat.Stat(edges).mean[0], 2),
        "hist": small.histogram(),
    }


def _motion(a: dict[str, Any], b: dict[str, Any]) -> float:
    if not a or not b or len(a["hist"]) != len(b["hist"]):
        return 0.0
    return sum(abs(x - y) for x, y in zip(a["hist"], b["hist"])) / sum(a["hist"])


def describe_frames_with_vlm(
    frames: list[Path], api_key: str | None, base_url: str, model: str
) -> list[str]:
    if not api_key or not frames:
        return []
    encoded = []
    for frame in frames[:4]:
        data = base64.b64encode(frame.read_bytes()).decode("utf-8")
        encoded.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{data}"}})
    body = {
        "model": model,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "用简短中文标签描述这些画面：主体、动作、场景。只输出逗号分隔的标签。"},
                    *encoded,
                ],
            }
        ],
        "max_tokens": 200,
    }
    try:
        response = requests.post(
            f"{base_url.rstrip('/')}/chat/completions",
            json=body,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=90,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return [tag.strip() for tag in re.split(r"[,，、]", content) if tag.strip()]
    except Exception:
        return []


def _build_candidates(features: list[dict[str, Any]], duration: float, interval: float) -> list[dict[str, Any]]:
    if not features or duration <= 0:
        return []
    motions = [_motion(features[i - 1], features[i]) if i else 0.0 for i in range(len(features))]
    max_motion = max(motions) or 1.0
    max_edge = max((f["edge"] for f in features), default=1.0) or 1.0
    windows = []
    for index, feature in enumerate(features):
        start = max(0.0, index * interval - 0.5)
        end = min(duration, start + min(5.0, max(2.0, interval * 2)))
        if end <= start:
            continue
        motion_ratio = motions[index] / max_motion
        motion_score = 1.0 - min(abs(motion_ratio - 0.45) / 0.55, 1.0)
        edge_score = feature["edge"] / max_edge
        brightness_score = 1.0 - min(abs(feature["brightness"] - 140) / 140.0, 1.0)
        score = 0.45 * motion_score + 0.35 * edge_score + 0.20 * brightness_score
        windows.append(
            {
                "start": round(start, 2),
                "end": round(end, 2),
                "score": round(score, 3),
                "brightness": feature["brightness"],
                "edge": feature["edge"],
            }
        )
    windows.sort(key=lambda item: item["score"], reverse=True)
    return windows[:6]


def analyze_clips(
    clips_dir: Path,
    work_dir: Path,
    interval: float = 2.0,
    vlm_api_key: str | None = None,
    vlm_base_url: str = "https://api.openai.com/v1",
    vlm_model: str = "gpt-4o-mini",
) -> list[dict[str, Any]]:
    clips = sorted(p for p in clips_dir.iterdir() if p.suffix.lower() in VIDEO_SUFFIXES)
    results = []
    for index, clip in enumerate(clips):
        duration = probe_duration(clip)
        frame_dir = work_dir / f"frames_{index:02d}"
        frames = extract_frames(clip, frame_dir, interval=interval) if duration > 0 else []
        features = [_frame_features(frame) for frame in frames]
        tags = []
        if features:
            avg_brightness = sum(f["brightness"] for f in features) / len(features)
            avg_edge = sum(f["edge"] for f in features) / len(features)
            tags.append("明亮场景" if avg_brightness > 110 else "柔和暗光")
            tags.append("细节丰富" if avg_edge > 8 else "画面简洁")
        tags.extend(describe_frames_with_vlm(frames, vlm_api_key, vlm_base_url, vlm_model))
        results.append(
            {
                "id": clip.name,
                "path": str(clip),
                "duration": round(duration, 2),
                "tags": tags,
                "candidates": _build_candidates(features, duration, interval),
            }
        )
    return results
