"""Use DeepSeek to turn script sentences + clip analysis into an EDL."""

from __future__ import annotations

import json
import re
from typing import Any

import requests

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"


def _compact_clips(analyses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    compact = []
    for item in analyses:
        candidates = [
            {"s": c["start"], "e": c["end"], "score": c["score"]}
            for c in item.get("candidates", [])[:4]
        ]
        compact.append(
            {
                "id": item["id"],
                "duration": item["duration"],
                "tags": item.get("tags", [])[:5],
                "candidates": candidates,
            }
        )
    return compact


def _fallback_edl(aligned: list[dict[str, Any]], analyses: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not analyses:
        return []
    shots = []
    for index, item in enumerate(aligned):
        clip = analyses[index % len(analyses)]
        start = min(2.0, max(0.0, clip["duration"] - 5.0))
        end = min(clip["duration"], start + 5.0)
        shots.append(
            {
                "sentence_index": index,
                "clip": clip["id"],
                "start": round(start, 2),
                "end": round(end, 2),
                "reason": "fallback sequential",
            }
        )
    return shots


def plan_edl(
    aligned: list[dict[str, Any]],
    analyses: list[dict[str, Any]],
    api_key: str,
    max_tokens: int = 1800,
) -> list[dict[str, Any]]:
    sentences = [
        {
            "i": item["index"],
            "text": item["text"],
            "start": item["start"],
            "end": item["end"],
        }
        for item in aligned
    ]
    prompt = (
        "你是短视频剪辑导演。根据每句话和素材候选时间段，输出严格 JSON 数组，"
        "每个元素包含 sentence_index, clip, start, end, reason。\n"
        "要求：1) 覆盖全部句子且顺序不变；2) clip 必须是素材 id；"
        "3) start/end 在该素材 duration 内，单镜头 1.5-6 秒；"
        "4) 优先使用 candidates 中 score 高的时间段；5) 只输出 JSON。\n"
        f"句子：{json.dumps(sentences, ensure_ascii=False)}\n"
        f"素材：{json.dumps(_compact_clips(analyses), ensure_ascii=False)}"
    )
    try:
        response = requests.post(
            DEEPSEEK_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "deepseek-chat",
                "messages": [
                    {"role": "system", "content": "你只输出可被 json.loads 解析的 JSON。"},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": max_tokens,
                "temperature": 1.0,
            },
            timeout=120,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()
        match = re.search(r"\[.*\]", content, flags=re.S)
        if not match:
            return _fallback_edl(aligned, analyses)
        shots = json.loads(match.group(0))
        if not isinstance(shots, list):
            return _fallback_edl(aligned, analyses)
        by_id = {item["id"]: item for item in analyses}
        cleaned = []
        for shot in shots:
            clip = by_id.get(str(shot.get("clip")))
            if not clip:
                continue
            start = max(0.0, min(float(shot.get("start", 0)), clip["duration"] - 0.5))
            end = min(clip["duration"], max(start + 1.0, float(shot.get("end", start + 3))))
            cleaned.append(
                {
                    "sentence_index": int(shot.get("sentence_index", len(cleaned))),
                    "clip": clip["id"],
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "reason": str(shot.get("reason", ""))[:80],
                }
            )
        return cleaned or _fallback_edl(aligned, analyses)
    except Exception:
        return _fallback_edl(aligned, analyses)
