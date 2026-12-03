"""Render an EDL into a final MP4 with aligned subtitles and BGM."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any


def _run(command: list[str], check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if check and result.returncode != 0:
        raise RuntimeError(f"ffmpeg failed: {result.stderr[-1200:]}")
    return result


def _escape_filter_path(path: Path) -> str:
    return str(path).replace("\\", "/").replace(":", "\\\\:")


def render_edl(
    edl: list[dict[str, Any]],
    clips: dict[str, Path],
    audio_path: Path,
    srt_path: Path,
    output: Path,
    bgm_path: Path | None = None,
    bgm_volume: float = 0.12,
    font_name: str = "Arial Unicode MS",
) -> Path:
    if not edl:
        raise ValueError("EDL is empty")
    work = output.parent / "_smart_edit_work"
    work.mkdir(parents=True, exist_ok=True)
    segments = []

    for index, shot in enumerate(edl):
        clip = clips.get(str(shot["clip"]))
        if not clip or not clip.exists():
            continue
        start = float(shot["start"])
        end = float(shot["end"])
        duration = max(0.5, end - start)
        segment = work / f"segment_{index:03d}.mp4"
        _run(
            [
                "ffmpeg", "-y", "-loglevel", "error",
                "-ss", f"{start:.3f}", "-i", str(clip),
                "-t", f"{duration:.3f}",
                "-vf", "scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=30,setsar=1",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                str(segment),
            ]
        )
        segments.append(segment)

    if not segments:
        raise RuntimeError("No segments were rendered")

    list_file = work / "concat.txt"
    list_file.write_text(
        "".join(f"file '{path}'\n" for path in segments), encoding="utf-8"
    )
    concat_path = work / "concat.mp4"
    _run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-f", "concat", "-safe", "0", "-i", str(list_file),
            "-c", "copy", str(concat_path),
        ]
    )

    subtitle_filter = f"subtitles={_escape_filter_path(srt_path)}"

    command = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(concat_path), "-i", str(audio_path),
    ]
    has_bgm = bool(bgm_path and bgm_path.exists() and bgm_volume > 0)
    if has_bgm:
        command.extend(["-i", str(bgm_path)])

    command.extend(["-vf", subtitle_filter])
    if has_bgm:
        command.extend(
            [
                "-filter_complex",
                f"[2:a]volume={bgm_volume:.3f},aresample=48000[bgm];"
                f"[1:a]aresample=48000[voice];"
                f"[voice][bgm]amix=inputs=2:duration=first:dropout_transition=2[a]",
                "-map", "0:v:0", "-map", "[a]",
            ]
        )
    else:
        command.extend(["-map", "0:v:0", "-map", "1:a:0"])

    command.extend(
        [
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
            "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "160k",
            "-shortest", str(output),
        ]
    )

    result = _run(command, check=False)
    if result.returncode != 0:
        command_no_sub = [part for part in command]
        vf_index = command_no_sub.index("-vf")
        del command_no_sub[vf_index : vf_index + 2]
        _run(command_no_sub)
    return output
