#!/usr/bin/env python3
"""
run_gpt.py

Run a GPT model (e.g. GPT-4o, GPT-5) on the benchmark.

GPT does not accept video files directly.  We sample frames from the local
video at a fixed rate (--fps) and cap the total number sent per query
(--max-frames).  Each frame is embedded as a base64 JPEG and labelled with
its timestamp so the model can reason about when things happen.

Usage
-----
    export OPENAI_API_KEY=sk-...
    python run_gpt.py --fps 1 --max-frames 256 --model gpt-4o

Output
------
    normalized/normalized_<model>.json   (compatible with compute_metrics.py)
"""

import argparse
import base64
import json
import os
import re
from pathlib import Path

import cv2
from openai import OpenAI


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--fps",        type=float, default=1,
                    help="Frames sampled per second of video (default: 1)")
parser.add_argument("--max-frames", type=int,   default=128,
                    help="Hard cap on frames sent per query - uniformly "
                         "thinned when the raw count exceeds this (default: 128)")
parser.add_argument("--model",      type=str,   default="gpt-4o",
                    help="OpenAI model name (default: gpt-4o)")
parser.add_argument("--video-dir",  type=str,   default="videos",
                    help="Directory containing the downloaded .mp4 files (default: videos/)")
parser.add_argument("--data",       type=str,   default="data/annotations.json",
                    help="Path to the benchmark annotations JSON (default: data/annotations.json)")
parser.add_argument("--out",        type=str,   default=None,
                    help="Output path (default: normalized/normalized_<model>.json)")
args = parser.parse_args()

OUT_PATH = Path(args.out or f"normalized/normalized_{args.model}.json")
client   = OpenAI(api_key=os.environ["OPENAI_API_KEY"])


# ---------------------------------------------------------------------------
# Frame extraction
# ---------------------------------------------------------------------------

def extract_frames(video_path: str) -> list:
    """
    Sample frames from a local video at args.fps, then uniformly thin to
    args.max_frames if needed.

    Returns a list of (timestamp_seconds, base64_jpeg_str) tuples.
    """
    cap       = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step      = max(1, int(round(video_fps / args.fps)))

    frames = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            ts = idx / video_fps
            _, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
            frames.append((ts, base64.b64encode(buf).decode()))
        idx += 1
    cap.release()

    if len(frames) > args.max_frames:
        n = args.max_frames
        frames = [frames[int(i * len(frames) / n)] for i in range(n)]

    return frames


# ---------------------------------------------------------------------------
# GPT query
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = (
    "Watch the provided video and answer the following question:\n\n"
    "{query_text}\n\n"
    "Return ONLY a JSON array of temporal intervals where the event occurs,\n"
    "each formatted as [start_seconds, end_seconds].\n"
    "Return [] if the event does not occur. No explanation.\n\n"
    "Example: [[12.5, 18.0], [45.0, 51.3]]"
)


def query_gpt(frames: list, query_text: str) -> list:
    content = []
    for ts, b64 in frames:
        content.append({"type": "text", "text": f"[t={ts:.1f}s]"})
        content.append({"type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}",
                                      "detail": "low"}})
    content.append({"type": "text", "text": PROMPT_TEMPLATE.format(query_text=query_text)})
    response = client.chat.completions.create(
        model=args.model,
        messages=[{"role": "user", "content": content}],
        temperature=0,
        max_tokens=512,
    )
    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```[a-z]*\n?|\n?```$", "", raw)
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
    """Resolve the local video file for a record using its `video_name` field."""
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
        url   = video["url"]
        path  = video_path_for(video)
        print(f"\n{video['video_name']}  ({url})")

        if not Path(path).exists():
            print(f"  SKIP - video not found at {path}")
            frames = []
        else:
            frames = extract_frames(path)
            print(f"  {len(frames)} frames  "
                  f"({args.fps} fps, cap={args.max_frames})")

        for query in video["queries"]:
            qid         = query["query_id"]
            is_negative = "negative" in query.get("query_types", [])
            gt          = get_gt_intervals(query)

            if frames:
                try:
                    pred = query_gpt(frames, query["query_text"])
                except Exception as e:
                    print(f"  ERROR {qid}: {e}")
                    pred = []
            else:
                pred = []

            records.append({
                "query_id":       qid,
                "model":          args.model,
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
