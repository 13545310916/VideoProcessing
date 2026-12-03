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


def build_visual_queries(aligned: list[dict[str, Any]], api_key: str) -> list[str]:
    """Translate narration sentences into short image-retrieval phrases."""
    sentences = [item["text"] for item in aligned]
    prompt = (
        "把每句口播压缩成用于匹配视频画面的检索词。严格规则："
        "1) 每条不超过10个汉字；2) 只写画面里能看见的主体+动作/场景；"
        "3) 不要照抄原句，不要标点和语气词；4) 输出 JSON 字符串数组，长度与输入一致。\n"
        "例：'刚到家的小布偶，第一件事竟然是……先探出半个脑袋' -> '小猫从航空箱探头'；"
        "'可逗猫棒一甩，地板直接变它的主场' -> '小猫玩逗猫棒'。\n"
        f"句子：{json.dumps(sentences, ensure_ascii=False)}"
    )
    try:
        response = requests.post(
            DEEPSEEK_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": "deepseek-chat",
                "messages": [
                    {"role": "system", "content": "你只输出 JSON 字符串数组。"},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": 600,
                "temperature": 0.2,
            },
            timeout=90,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"].strip()
        match = re.search(r"\[.*\]", content, flags=re.S)
        if not match:
            return sentences
        queries = json.loads(match.group(0))
        if isinstance(queries, list) and len(queries) == len(sentences):
            return [str(query) for query in queries]
    except Exception:
        pass
    return sentences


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


def plan_edl_semantic(
    aligned: list[dict[str, Any]],
    semantic_scores: list[dict[str, Any]],
    analyses: list[dict[str, Any]],
    min_clip_score: float = 35.0,
    min_shot_score: float = 40.0,
    dedupe_seconds: float = 1.5,
) -> list[dict[str, Any]]:
    """Build an EDL with admission thresholds and low-confidence fallback."""
    by_id = {item["id"]: item for item in analyses}
    admissible = {
        item["id"]: item
        for item in analyses
        if float(item.get("semantic_max_score", 0)) >= min_clip_score
    }
    if not admissible:
        admissible = by_id
    scores_by_index = {item["sentence_index"]: item["candidates"] for item in semantic_scores}
    last_end: dict[str, float] = {}
    last_start: dict[str, float] = {}
    last_clip: str | None = None
    shots = []

    for index, item in enumerate(aligned):
        duration = min(6.0, max(1.2, float(item.get("duration", 3.0))))
        all_candidates = sorted(
            scores_by_index.get(index, []), key=lambda c: c.get("score", 0), reverse=True
        )
        candidates = [
            c for c in all_candidates
            if c["clip"] in admissible and float(c.get("score", 0)) >= min_shot_score
        ]

        chosen = None
        for candidate in candidates:
            clip = by_id.get(candidate["clip"])
            if not clip:
                continue
            clip_id = clip["id"]
            if candidate["start"] + 0.2 < last_end.get(clip_id, 0.0):
                continue
            if clip_id == last_clip and abs(float(candidate["start"]) - last_start.get(clip_id, -99)) < dedupe_seconds:
                continue
            chosen = candidate
            break

        if chosen is None and shots:
            previous = shots[-1]
            clip = by_id[previous["clip"]]
            start = float(previous["end"])
            if start + duration > clip["duration"]:
                start = 0.0
            end = min(clip["duration"], start + duration)
            shots.append(
                {
                    "sentence_index": index,
                    "clip": clip["id"],
                    "start": round(start, 2),
                    "end": round(end, 2),
                    "reason": "low confidence: extended previous shot",
                    "semantic_score": 0.0,
                    "low_confidence": True,
                }
            )
            last_end[clip["id"]] = end
            last_start[clip["id"]] = start
            last_clip = clip["id"]
            continue

        if chosen is None:
            chosen = all_candidates[0] if all_candidates else None
        if chosen is None:
            fallback = _fallback_edl([item], analyses)
            if not fallback:
                continue
            chosen = fallback[0]

        clip = by_id[chosen["clip"]]
        start = max(float(chosen["start"]), last_end.get(clip["id"], 0.0))
        if start + duration > clip["duration"]:
            start = max(0.0, clip["duration"] - duration)
        end = min(clip["duration"], start + duration)
        last_end[clip["id"]] = end
        last_start[clip["id"]] = start
        last_clip = clip["id"]
        score = float(chosen.get("score", 0))
        shots.append(
            {
                "sentence_index": index,
                "clip": clip["id"],
                "start": round(start, 2),
                "end": round(end, 2),
                "reason": f"CLIP semantic score {score:.3f}",
                "semantic_score": round(score, 4),
                "low_confidence": score < min_shot_score,
            }
        )
    return shots
