"""CLI entrypoint for the smart editing pipeline."""

from __future__ import annotations

import argparse
import json
import os
import tomllib
from pathlib import Path

from . import align, analyze, planner, renderer, semantic, self_eval


def _config_key(name: str) -> str | None:
    config_path = Path(__file__).resolve().parents[1] / "config.toml"
    if not config_path.exists():
        return None
    with config_path.open("rb") as handle:
        data = tomllib.load(handle)
    return data.get("app", {}).get(name) or None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Smart edit: analysis -> EDL -> render")
    parser.add_argument("--clips-dir", required=True, type=Path)
    parser.add_argument("--script-file", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--theme", default="smart_edit")
    parser.add_argument("--voice", default="zh-CN-XiaoxiaoNeural")
    parser.add_argument("--bgm", type=Path)
    parser.add_argument("--bgm-volume", type=float, default=0.12)
    parser.add_argument("--deepseek-key")
    parser.add_argument("--vlm-key")
    parser.add_argument("--vlm-base-url", default="https://api.openai.com/v1")
    parser.add_argument("--vlm-model", default="gpt-4o-mini")
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--edl-file", type=Path, help="Reuse a saved EDL without calling DeepSeek")
    parser.add_argument("--no-semantic", action="store_true", help="Disable Chinese CLIP semantic matching")
    parser.add_argument("--min-clip-score", type=float, default=35.0)
    parser.add_argument("--min-shot-score", type=float, default=40.0)
    parser.add_argument("--dedupe-seconds", type=float, default=1.5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    script = args.script_file.read_text(encoding="utf-8").strip()
    if not script:
        raise SystemExit("Script is empty")

    api_key = args.deepseek_key or os.getenv("DEEPSEEK_API_KEY") or _config_key("deepseek_api_key")
    if not api_key:
        raise SystemExit("DeepSeek API key is required")

    work_dir = args.output.parent / f"_smart_edit_{args.theme}"
    work_dir.mkdir(parents=True, exist_ok=True)

    print("[1/5] analyzing clips", flush=True)
    analyses = analyze.analyze_clips(
        args.clips_dir,
        work_dir,
        interval=args.interval,
        vlm_api_key=args.vlm_key or os.getenv("VLM_API_KEY"),
        vlm_base_url=args.vlm_base_url,
        vlm_model=args.vlm_model,
    )
    if not analyses:
        raise SystemExit("No clips found")
    print("[2/5] synthesizing narration and word timings", flush=True)
    audio_path = work_dir / "narration.wav"
    boundaries = align.synthesize_with_timings(script, audio_path, voice=args.voice)
    audio_duration = analyze.probe_duration(audio_path)
    sentences = align.split_sentences(script)
    aligned = align.align_sentences(sentences, boundaries, audio_duration)
    srt_path = align.write_srt(aligned, work_dir / "aligned.srt")
    ass_path = align.write_ass(aligned, work_dir / "aligned.ass")

    print("[3/5] planning EDL", flush=True)
    if args.edl_file and args.edl_file.exists():
        edl = json.loads(args.edl_file.read_text(encoding="utf-8"))
    else:
        edl = None
        if not args.no_semantic and semantic.semantic_available():
            print("   using Chinese CLIP semantic matching", flush=True)
            queries = planner.build_visual_queries(aligned, api_key)
            (work_dir / "visual_queries.json").write_text(
                json.dumps(queries, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            proxy = [
                {"index": item["index"], "text": query, "duration": item["duration"]}
                for item, query in zip(aligned, queries)
            ]
            scores = semantic.score_sentences(proxy, analyses, work_dir)
            (work_dir / "analysis.json").write_text(
                json.dumps(analyses, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            if scores:
                edl = planner.plan_edl_semantic(
                    aligned,
                    scores,
                    analyses,
                    min_clip_score=args.min_clip_score,
                    min_shot_score=args.min_shot_score,
                    dedupe_seconds=args.dedupe_seconds,
                )
        if edl is None:
            edl = planner.plan_edl(aligned, analyses, api_key)
    (work_dir / "edl.json").write_text(
        json.dumps(edl, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("[4/5] rendering", flush=True)
    clips = {item["id"]: Path(item["path"]) for item in analyses}
    renderer.render_edl(
        edl=edl,
        clips=clips,
        audio_path=audio_path,
        srt_path=ass_path,
        output=args.output,
        bgm_path=args.bgm,
        bgm_volume=args.bgm_volume,
    )

    print("[5/5] self-evaluating", flush=True)
    checks = self_eval.evaluate(args.output, audio_path, edl, srt_path)
    summary = {
        "output": str(args.output),
        "edl": edl,
        "checks": checks,
        "work_dir": str(work_dir),
    }
    (work_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
