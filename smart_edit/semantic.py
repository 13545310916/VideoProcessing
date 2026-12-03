"""Chinese CLIP semantic scoring between script sentences and video frames."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from PIL import Image

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

_MODEL_NAME = "OFA-Sys/chinese-clip-vit-base-patch16"
_MODEL = None
_PROCESSOR = None


def _load_model():
    global _MODEL, _PROCESSOR
    if _MODEL is None:
        import torch
        from transformers import ChineseCLIPModel, ChineseCLIPProcessor

        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        _PROCESSOR = ChineseCLIPProcessor.from_pretrained(_MODEL_NAME)
        try:
            _MODEL = ChineseCLIPModel.from_pretrained(_MODEL_NAME, use_safetensors=True)
        except Exception:
            _MODEL = ChineseCLIPModel.from_pretrained(_MODEL_NAME)
        _MODEL.eval()
    return _MODEL, _PROCESSOR


def semantic_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        return True
    except ImportError:
        return False


def score_sentences(
    aligned: list[dict[str, Any]],
    analyses: list[dict[str, Any]],
    work_dir: Path,
    max_frames_per_clip: int = 30,
) -> list[dict[str, Any]]:
    """Return per-sentence ranked (clip, start, end, score) candidates."""
    if not semantic_available():
        return []
    import torch

    try:
        model, processor = _load_model()
    except Exception:
        return []
    texts = [item["text"] for item in aligned]
    if not texts:
        return []

    results = []
    for clip_index, analysis in enumerate(analyses):
        frame_dir = work_dir / f"frames_{clip_index:02d}"
        frames = sorted(frame_dir.glob("frame_*.jpg"))[:max_frames_per_clip]
        if not frames:
            continue
        images = [Image.open(frame).convert("RGB") for frame in frames]
        with torch.no_grad():
            inputs = processor(text=texts, images=images, return_tensors="pt", padding=True)
            logits = model(**inputs).logits_per_image.cpu().numpy()
        analysis["semantic_frames"] = []
        for frame_index, frame in enumerate(frames):
            frame_no = int(frame.stem.split("_")[-1])
            timestamp = round(max(0.0, (frame_no - 1) * 2.0), 2)
            scores = [round(float(logits[frame_index, text_index]), 4) for text_index in range(len(texts))]
            analysis["semantic_frames"].append({"time": timestamp, "scores": scores})
        analysis["semantic_max_score"] = round(
            max(float(value) for frame in analysis["semantic_frames"] for value in frame["scores"]), 4
        )

    for text_index, item in enumerate(aligned):
        duration = min(6.0, max(1.2, float(item.get("duration", 3.0))))
        candidates = []
        for analysis in analyses:
            for frame in analysis.get("semantic_frames", []):
                start = max(0.0, frame["time"] - 0.5)
                end = min(float(analysis["duration"]), start + duration)
                if end <= start:
                    continue
                candidates.append(
                    {
                        "clip": analysis["id"],
                        "start": round(start, 2),
                        "end": round(end, 2),
                        "score": round(float(frame["scores"][text_index]), 4),
                    }
                )
        candidates.sort(key=lambda c: c["score"], reverse=True)
        results.append({"sentence_index": item["index"], "candidates": candidates[:12]})
    return results
