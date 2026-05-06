#!/usr/bin/env python3
"""
run_internvl.py

Run an InternVL3.5 model on the benchmark.

InternVL3.5 ships with ``trust_remote_code=True`` modeling files and a
``model.chat()`` API.  This script follows the official quick-start pattern
from the InternVL3.5 Hugging Face model card: it samples N frames from each
local mp4 with ``decord``, applies the dynamic image tiling preprocessing
expected by the model, then issues one ``model.chat()`` call per query with a
``Frame{i}: <image>\\n`` prefix so the model can reason temporally.

Usage
-----
    python run_internvl.py --model OpenGVLab/InternVL3_5-8B
    python run_internvl.py --model OpenGVLab/InternVL3_5-38B --num-segments 16

Output
------
    normalized/normalized_<model_label>.json   (compatible with compute_metrics.py)

Dependencies
------------
    pip install "transformers>=4.49" decord pillow torchvision einops timm \
                accelerate sentencepiece
    # CUDA-enabled PyTorch must be installed separately; see https://pytorch.org/.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms as T
from decord import VideoReader, cpu
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--model", type=str, default="OpenGVLab/InternVL3_5-8B",
                    help="HF repo id or local path of an InternVL3.5 checkpoint "
                         "(default: OpenGVLab/InternVL3_5-8B)")
parser.add_argument("--label", type=str, default=None,
                    help="Short label used in output filename / 'model' field. "
                         "Defaults to a sanitised version of --model.")
parser.add_argument("--num-segments", type=int, default=128,
                    help="Number of frames uniformly sampled per video (default: 128). "
                         "Override with a smaller value to reduce VRAM/latency on small GPUs.")
parser.add_argument("--max-num", type=int, default=1,
                    help="Maximum number of dynamic image tiles per frame. "
                         "1 keeps memory low and matches the official video "
                         "quick-start example. Increase for higher fidelity.")
parser.add_argument("--input-size", type=int, default=448,
                    help="Per-tile input resolution (default: 448)")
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
parser.add_argument("--dtype", type=str, default="bfloat16",
                    choices=("bfloat16", "float16", "float32"),
                    help="Torch dtype for the model (default: bfloat16)")
args = parser.parse_args()


def _safe_label(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("_")


MODEL_LABEL = args.label or _safe_label(args.model.split("/")[-1])
OUT_PATH = Path(args.out or f"normalized/normalized_{MODEL_LABEL}.json")


# ---------------------------------------------------------------------------
# Video preprocessing (verbatim from the InternVL3.5 model card)
# ---------------------------------------------------------------------------
# The constants and helper functions below are the standard preprocessing
# pipeline shipped with InternVL3.5 on Hugging Face. They build the
# (pixel_values, num_patches_list) tuple expected by ``model.chat()``.

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size: int):
    return T.Compose([
        T.Lambda(lambda img: img.convert("RGB") if img.mode != "RGB" else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    best_ratio_diff = float("inf")
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect = ratio[0] / ratio[1]
        diff = abs(aspect_ratio - target_aspect)
        if diff < best_ratio_diff:
            best_ratio_diff = diff
            best_ratio = ratio
        elif diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = {
        (i, j)
        for n in range(min_num, max_num + 1)
        for i in range(1, n + 1)
        for j in range(1, n + 1)
        if min_num <= i * j <= max_num
    }
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )
    target_w = image_size * target_aspect[0]
    target_h = image_size * target_aspect[1]
    blocks = target_aspect[0] * target_aspect[1]

    resized_img = image.resize((target_w, target_h))
    processed_images = []
    for i in range(blocks):
        cols = target_w // image_size
        box = (
            (i % cols) * image_size,
            (i // cols) * image_size,
            ((i % cols) + 1) * image_size,
            ((i // cols) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def get_frame_indices(bound, fps, max_frame, first_idx=0, num_segments=32):
    if bound:
        start, end = bound
    else:
        start, end = -100000, 100000
    start_idx = max(first_idx, round(start * fps))
    end_idx = min(round(end * fps), max_frame)
    seg_size = float(end_idx - start_idx) / num_segments
    return np.array([
        int(start_idx + (seg_size / 2) + np.round(seg_size * i))
        for i in range(num_segments)
    ])


def load_video(video_path: str, bound=None, input_size: int = 448,
               max_num: int = 1, num_segments: int = 32):
    vr = VideoReader(video_path, ctx=cpu(0), num_threads=1)
    max_frame = len(vr) - 1
    fps = float(vr.get_avg_fps())

    transform = build_transform(input_size=input_size)
    frame_indices = get_frame_indices(bound, fps, max_frame,
                                      first_idx=0, num_segments=num_segments)

    pixel_values_list, num_patches_list = [], []
    for idx in frame_indices:
        frame = Image.fromarray(vr[idx].asnumpy()).convert("RGB")
        tiles = dynamic_preprocess(frame, image_size=input_size,
                                   use_thumbnail=True, max_num=max_num)
        pixel_values_list.append(torch.stack([transform(t) for t in tiles]))
        num_patches_list.append(len(tiles))

    return torch.cat(pixel_values_list), num_patches_list


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16":  torch.float16,
    "float32":  torch.float32,
}

print(f"Loading {args.model} ...")
model = AutoModel.from_pretrained(
    args.model,
    torch_dtype=DTYPE_MAP[args.dtype],
    trust_remote_code=True,
    device_map=args.device_map,
).eval()
tokenizer = AutoTokenizer.from_pretrained(
    args.model, trust_remote_code=True, use_fast=False
)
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

GENERATION_CONFIG = dict(max_new_tokens=args.max_new_tokens, do_sample=False)


def query_internvl(pixel_values: torch.Tensor, num_patches_list: list, query_text: str) -> list:
    """Run a single query against a pre-encoded video."""
    pixel_values_dev = pixel_values.to(DTYPE_MAP[args.dtype]).to(model.device)
    video_prefix = "".join([f"Frame{i + 1}: <image>\n" for i in range(len(num_patches_list))])
    question = video_prefix + PROMPT_TEMPLATE.format(query_text=query_text)

    response = model.chat(
        tokenizer,
        pixel_values_dev,
        question,
        GENERATION_CONFIG,
        num_patches_list=num_patches_list,
        history=None,
        return_history=False,
    )
    raw = response.strip()
    raw = re.sub(r"^```[a-z]*\n?|\n?```$", "", raw)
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

        pixel_values = num_patches_list = None
        if not Path(path).exists():
            print(f"  SKIP - video not found at {path}")
        else:
            try:
                pixel_values, num_patches_list = load_video(
                    path,
                    input_size=args.input_size,
                    max_num=args.max_num,
                    num_segments=args.num_segments,
                )
                print(f"  loaded {len(num_patches_list)} frames "
                      f"({sum(num_patches_list)} tiles total)")
            except Exception as e:
                print(f"  failed to load video: {e}")
                pixel_values = num_patches_list = None

        for query in video["queries"]:
            qid = query["query_id"]
            is_negative = "negative" in query.get("query_types", [])
            gt = get_gt_intervals(query)

            if pixel_values is not None:
                try:
                    pred = query_internvl(pixel_values, num_patches_list,
                                          query["query_text"])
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
