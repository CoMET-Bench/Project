#!/usr/bin/env python3
"""
run_qwen3vl.py

Run a Qwen3-VL Instruct model on the benchmark.

Loads a Qwen3-VL checkpoint via Hugging Face Transformers and uses the
official ``qwen-vl-utils`` helper to feed each local mp4 to the model. The
chat template, video token preprocessing, and pixel budgets are all handled
by the official utilities, so all this script does on top is iterate the
benchmark, parse JSON outputs, and write the standard normalized record
schema consumed by ``compute_metrics.py``.

Usage
-----
    python run_qwen3vl.py --model Qwen/Qwen3-VL-8B-Instruct
    python run_qwen3vl.py --model Qwen/Qwen3-VL-30B-A3B-Instruct \
                          --max-frames 128 --fps 1.0

Output
------
    normalized/normalized_<model_label>.json   (compatible with compute_metrics.py)

Dependencies
------------
    pip install "transformers>=4.49" "qwen-vl-utils[decord]" accelerate
    # CUDA-enabled PyTorch must be installed separately following the official
    # PyTorch instructions for your hardware:  https://pytorch.org/get-started/
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

# `qwen-vl-utils` is the official helper package shipped with Qwen3-VL. It
# handles video frame extraction, image tiling, and pixel budgets so this
# script does not have to.
from qwen_vl_utils import process_vision_info


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="Qwen/Qwen3-VL-8B-Instruct",
                    help="HF repo id or local path of a Qwen3-VL Instruct checkpoint "
                         "(default: Qwen/Qwen3-VL-8B-Instruct)")
parser.add_argument("--label", type=str, default=None,
                    help="Short label used in output filename / 'model' field. "
                         "Defaults to a sanitised version of --model.")
parser.add_argument("--max-frames", type=int, default=128,
                    help="Maximum number of frames sampled from each video (default: 128)")
parser.add_argument("--fps", type=float, default=1.0,
                    help="Target frame rate when sampling frames from each video (default: 1.0)")
parser.add_argument("--max-pixels", type=int, default=602112,
                    help="Per-frame pixel cap forwarded to qwen-vl-utils. "
                         "Lower this on small GPUs to reduce VRAM. (default: 602112)")
parser.add_argument("--max-new-tokens", type=int, default=512,
                    help="Maximum number of generated tokens per query (default: 512)")
parser.add_argument("--video-dir", type=str, default="videos",
                    help="Directory containing the downloaded .mp4 files (default: videos/)")
parser.add_argument("--data", type=str, default="data/annotations.json",
                    help="Path to the benchmark annotations JSON (default: data/annotations.json)")
parser.add_argument("--out", type=str, default=None,
                    help="Output path (default: normalized/normalized_<label>.json)")
parser.add_argument("--device-map", type=str, default="auto",
                    help="Transformers device_map argument (default: auto)")
parser.add_argument("--dtype", type=str, default="auto",
                    choices=("auto", "bfloat16", "float16", "float32"),
                    help="Torch dtype for the model (default: auto)")
args = parser.parse_args()


def _safe_label(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_")


MODEL_LABEL = args.label or _safe_label(args.model.split("/")[-1])
OUT_PATH = Path(args.out or f"normalized/normalized_{MODEL_LABEL}.json")


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _resolve_dtype(name: str):
    if name == "auto":
        return "auto"
    return getattr(torch, name)


print(f"Loading {args.model} ...")
model = Qwen3VLForConditionalGeneration.from_pretrained(
    args.model,
    dtype=_resolve_dtype(args.dtype),
    device_map=args.device_map,
)
model.eval()
processor = AutoProcessor.from_pretrained(args.model)
print("Model ready.")


# ---------------------------------------------------------------------------
# Inference
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = (
    "Watch the provided video and answer the following question:\n\n"
    "{query_text}\n\n"
    "Return ONLY a JSON array of temporal intervals where the event occurs,\n"
    "each formatted as [start_seconds, end_seconds].\n"
    "Return [] if the event does not occur. No explanation.\n\n"
    "Example: [[12.5, 18.0], [45.0, 51.3]]"
)


def query_qwen(video_path: str, query_text: str) -> list:
    """Run a single query against a single local video file."""
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": f"file://{os.path.abspath(video_path)}",
                    "max_pixels": args.max_pixels,
                    "fps": args.fps,
                    "max_frames": args.max_frames,
                },
                {"type": "text", "text": PROMPT_TEMPLATE.format(query_text=query_text)},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
        )

    # Strip the prompt tokens before decoding so we keep only the new output.
    generated_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    raw = processor.batch_decode(
        generated_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
    )[0].strip()

    # Strip optional ```json ... ``` fencing
    raw = re.sub(r"^```[a-z]*\n?|\n?```$", "", raw)
    # Some models emit additional prose; keep only the first JSON array
    match = re.search(r"\[[\s\S]*\]", raw)
    if match:
        raw = match.group(0)
    return json.loads(raw)


# ---------------------------------------------------------------------------
# Ground-truth helpers
# ---------------------------------------------------------------------------

def parse_ts(ts: str) -> float:
    h, m, s = ts.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def get_gt_intervals(query: dict) -> list:
    seen, intervals = set(), []
    for ann in query.get("annotations", []):
        start, end = parse_ts(ann["start_timestamp"]), parse_ts(ann["end_timestamp"])
        if (start, end) not in seen:
            seen.add((start, end))
            intervals.append([start, end])
    return intervals


def video_path_for(record: dict) -> str:
    return str(Path(args.video_dir) / f"{record['video_name']}.mp4")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    with open(args.data, encoding="utf-8") as f:
        videos = json.load(f)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    records = []

    for video in videos:
        url = video["url"]
        path = video_path_for(video)
        print(f"\n{video['video_name']}  ({url})")

        if not Path(path).exists():
            print(f"  SKIP - video not found at {path}")
            video_ok = False
        else:
            video_ok = True

        for query in video["queries"]:
            qid = query["query_id"]
            is_negative = "negative" in query.get("query_types", [])
            gt = get_gt_intervals(query)

            if video_ok:
                try:
                    pred = query_qwen(path, query["query_text"])
                except Exception as e:
                    print(f"  ERROR {qid}: {e}")
                    pred = []
            else:
                pred = []

            records.append({
                "query_id":       qid,
                "model":          MODEL_LABEL,
                "video_url":      url,
                "video_name":     video["video_name"],
                "query_text":     query["query_text"],
                "gt_intervals":   gt,
                "pred_intervals": pred,
                "is_negative":    is_negative,
            })
            print(f"  {qid}  pred={pred}")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"\nSaved {len(records)} records -> {OUT_PATH}")


if __name__ == "__main__":
    main()
