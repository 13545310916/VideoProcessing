"""Smart editing API: analysis -> EDL -> aligned render."""

from __future__ import annotations

import json
import shutil
import uuid
from pathlib import Path
from typing import Annotated

from fastapi import File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from app.config import config
from app.controllers.v1.base import new_router
from smart_edit import align, analyze, planner, renderer, semantic, self_eval

router = new_router()

BASE_DIR = Path(config.root_dir) / "storage" / "smart_edit"
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "outputs"


@router.post("/smart-edit")
def smart_edit_video(
    files: Annotated[list[UploadFile], File(description="Raw video clips")],
    script: Annotated[str, Form(description="Approved narration script")],
    theme: Annotated[str, Form()] = "smart_edit",
    voice: Annotated[str, Form()] = "zh-CN-XiaoxiaoNeural",
    bgm_volume: Annotated[float, Form()] = 0.12,
    min_clip_score: Annotated[float, Form()] = 35.0,
    min_shot_score: Annotated[float, Form()] = 40.0,
) -> JSONResponse:
    job_id = uuid.uuid4().hex
    job_dir = UPLOAD_DIR / job_id
    clips_dir = job_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    for upload in files:
        suffix = Path(upload.filename or "clip.mp4").suffix or ".mp4"
        with (clips_dir / f"{uuid.uuid4().hex}{suffix}").open("wb") as handle:
            shutil.copyfileobj(upload.file, handle)

    script_path = job_dir / "script.txt"
    script_path.write_text(script.strip(), encoding="utf-8")
    output = OUTPUT_DIR / f"{job_id}.mp4"
    output.parent.mkdir(parents=True, exist_ok=True)

    analyses = analyze.analyze_clips(clips_dir, job_dir / "frames")
    if not analyses:
        return JSONResponse(status_code=400, content={"status": 400, "message": "No usable clips"})

    audio_path = job_dir / "narration.wav"
    boundaries = align.synthesize_with_timings(script.strip(), audio_path, voice=voice)
    audio_duration = analyze.probe_duration(audio_path)
    sentences = align.split_sentences(script.strip())
    aligned = align.align_sentences(sentences, boundaries, audio_duration)
    srt_path = align.write_srt(aligned, job_dir / "aligned.srt")
    ass_path = align.write_ass(aligned, job_dir / "aligned.ass")

    api_key = config.app.get("deepseek_api_key")
    if not api_key:
        return JSONResponse(status_code=400, content={"status": 400, "message": "DeepSeek API key missing"})

    edl = None
    if semantic.semantic_available():
        queries = planner.build_visual_queries(aligned, api_key)
        proxy = [
            {"index": item["index"], "text": query, "duration": item["duration"]}
            for item, query in zip(aligned, queries)
        ]
        scores = semantic.score_sentences(proxy, analyses, job_dir)
        if scores:
            edl = planner.plan_edl_semantic(
                aligned,
                scores,
                analyses,
                min_clip_score=min_clip_score,
                min_shot_score=min_shot_score,
            )
    if edl is None:
        edl = planner.plan_edl(aligned, analyses, api_key)
    (job_dir / "edl.json").write_text(
        json.dumps(edl, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    bgm_path = Path(config.root_dir) / "resource" / "songs" / "output000.mp3"
    clips = {item["id"]: Path(item["path"]) for item in analyses}
    renderer.render_edl(
        edl=edl,
        clips=clips,
        audio_path=audio_path,
        srt_path=ass_path,
        output=output,
        bgm_path=bgm_path if bgm_volume > 0 else None,
        bgm_volume=bgm_volume,
    )
    checks = self_eval.evaluate(output, audio_path, edl, srt_path)

    return JSONResponse(
        content={
            "status": 200,
            "data": {
                "job_id": job_id,
                "download_url": f"/api/v1/smart-edit/download/{job_id}.mp4",
                "edl": edl,
                "checks": checks,
            },
        }
    )


@router.get("/smart-edit/download/{filename}")
def smart_edit_download(filename: str) -> FileResponse:
    path = OUTPUT_DIR / filename
    if not path.exists() or path.parent != OUTPUT_DIR:
        return JSONResponse(status_code=404, content={"status": 404, "message": "Not found"})
    return FileResponse(path, media_type="video/mp4", filename=filename)
