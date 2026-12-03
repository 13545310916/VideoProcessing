"""Synthesize narration and derive word/sentence level timings with Edge TTS."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Any

import edge_tts

PUNCTUATION = set("，。！？；：、,.;:!?\n\r\t 。")


def _clean(text: str) -> str:
    return "".join(char for char in text if char not in PUNCTUATION and not char.isspace())


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[。！？!?；;])|(?<=，)|(?<=,)", text.strip())
    return [part.strip() for part in parts if part.strip()]


async def _synthesize(text: str, voice: str, output: Path, rate: str, volume: str) -> list[dict[str, Any]]:
    communicate = edge_tts.Communicate(text=text, voice=voice, rate=rate, volume=volume)
    boundaries: list[dict[str, Any]] = []
    with output.open("wb") as audio_file:
        async for chunk in communicate.stream():
            if chunk.get("type") == "audio" and chunk.get("data"):
                audio_file.write(chunk["data"])
            elif chunk.get("type") == "WordBoundary":
                boundaries.append(
                    {
                        "text": chunk.get("text", ""),
                        "start": round(chunk.get("offset", 0) / 10_000_000, 3),
                        "duration": round(chunk.get("duration", 0) / 10_000_000, 3),
                    }
                )
    return boundaries


def synthesize_with_timings(
    text: str,
    output: Path,
    voice: str = "zh-CN-XiaoxiaoNeural",
    rate: str = "+0%",
    volume: str = "+0%",
) -> list[dict[str, Any]]:
    return asyncio.run(_synthesize(text, voice, output, rate, volume))


def align_sentences(
    sentences: list[str],
    boundaries: list[dict[str, Any]],
    audio_duration: float,
) -> list[dict[str, Any]]:
    aligned = []
    cursor = 0
    consumed = 0
    total_chars = sum(len(_clean(sentence)) for sentence in sentences) or 1

    for index, sentence in enumerate(sentences):
        target = len(_clean(sentence))
        start = None
        end = None
        while cursor < len(boundaries) and consumed < target:
            event = boundaries[cursor]
            piece = _clean(event["text"])
            if start is None:
                start = event["start"]
            end = event["start"] + event["duration"]
            consumed += len(piece)
            cursor += 1

        if start is None:
            ratio_before = sum(len(_clean(s)) for s in sentences[:index]) / total_chars
            ratio_after = sum(len(_clean(s)) for s in sentences[: index + 1]) / total_chars
            start = round(audio_duration * ratio_before, 3)
            end = round(audio_duration * ratio_after, 3)
        else:
            start = round(max(0.0, start - 0.05), 3)
            end = round(min(audio_duration, end + 0.05), 3)

        if end <= start:
            end = round(min(audio_duration, start + 0.6), 3)

        aligned.append(
            {
                "index": index,
                "text": sentence,
                "start": start,
                "end": end,
                "duration": round(end - start, 3),
            }
        )

    return aligned


def _srt_time(seconds: float) -> str:
    milliseconds = max(0, int(seconds * 1000))
    hours, milliseconds = divmod(milliseconds, 3_600_000)
    minutes, milliseconds = divmod(milliseconds, 60_000)
    secs, milliseconds = divmod(milliseconds, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{milliseconds:03d}"


def _wrap_text(text: str, width: int = 14) -> str:
    return "\n".join(text[index : index + width] for index in range(0, len(text), width))


def write_srt(aligned: list[dict[str, Any]], output: Path) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for item in aligned:
        lines.extend(
            [
                str(item["index"] + 1),
                f"{_srt_time(item['start'])} --> {_srt_time(item['end'])}",
                _wrap_text(item["text"]),
                "",
            ]
        )
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def _ass_time(seconds: float) -> str:
    total = max(0, int(seconds * 100))
    hours, total = divmod(total, 360000)
    minutes, total = divmod(total, 6000)
    secs, centis = divmod(total, 100)
    return f"{hours}:{minutes:02d}:{secs:02d}.{centis:02d}"


def write_ass(
    aligned: list[dict[str, Any]],
    output: Path,
    font_name: str = "Arial Unicode MS",
    font_size: int = 56,
) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    style = (
        f"Style: Default,{font_name},{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,"
        f"-1,0,0,0,100,100,0,0,3,2,0,2,90,90,120,1"
    )
    header = [
        "[Script Info]",
        "ScriptType: v4.00+",
        "PlayResX: 1080",
        "PlayResY: 1920",
        "WrapStyle: 1",
        "",
        "[V4+ Styles]",
        "Format: Name,Fontname,Fontsize,PrimaryColour,SecondaryColour,OutlineColour,BackColour,Bold,Italic,Underline,StrikeOut,ScaleX,ScaleY,Spacing,Angle,BorderStyle,Outline,Shadow,Alignment,MarginL,MarginR,MarginV,Encoding",
        style,
        "",
        "[Events]",
        "Format: Layer,Start,End,Style,Name,MarginL,MarginR,MarginV,Effect,Text",
    ]
    events = []
    for item in aligned:
        text = _wrap_text(item["text"]).replace("\n", "\\N").replace(",", "，")
        events.append(
            f"Dialogue: 0,{_ass_time(item['start'])},{_ass_time(item['end'])},"
            f"Default,,0,0,0,,{text}"
        )
    output.write_text("\n".join(header + events) + "\n", encoding="utf-8")
    return output
