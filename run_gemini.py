#!/usr/bin/env python3
"""
run_gemini.py

Run a Gemini model on the benchmark.

Gemini accepts video files natively via the Files API - no frame extraction
needed.  The model samples frames internally at roughly 1 fps.  To reduce
the effective frame count for very long videos, use --sample-fps to
re-encode the video at a lower frame rate before uploading.

Usage
-----
    export GEMINI_API_KEY=...
    python run_gemini.py --model gemini-2.0-flash
    python run_gemini.py --model gemini-1.5-pro --sample-fps 0.5

Output
------
    normalized/normalized_<model>.json   (compatible with compute_metrics.py)
"""

import argparse
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from google import genai
from google.genai import types


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--model",      type=str,   default="gemini-2.0-flash",
                    help="Gemini model name (default: gemini-2.0-flash)")
parser.add_argument("--sample-fps", type=float, default=None,
                    help="Re-encode the video at this fps before uploading to "
                         "reduce the number of frames Gemini processes. "
                         "If omitted, the original video is uploaded as-is.")
parser.add_argument("--video-dir",  type=str,   default="videos",
                    help="Directory containing the downloaded .mp4 files (default: videos/)")
parser.add_argument("--data",       type=str,   default="data/annotations.json",
                    help="Path to the benchmark annotations JSON (default: data/annotations.json)")
parser.add_argument("--out",        type=str,   default=None,
                    help="Output path (default: normalized/normalized_<model>.json)")
args = parser.parse_args()

OUT_PATH = Path(args.out or f"normalized/normalized_{args.model}.json")
client   = genai.Client(api_key=os.environ["GEMINI_API_KEY"])


# ---------------------------------------------------------------------------
# Video preparation and upload
# ---------------------------------------------------------------------------

def resample_video(src: str, fps: float, dst: str):
    """Re-encode src at the given fps using ffmpeg and write to dst."""
    subprocess.run(
        ["ffmpeg", "-y", "-i", src, "-vf", f"fps={fps}", "-an", dst],
        check=True, capture_output=True,
    )


def upload_video(video_path: str) -> object:
    """
    Upload a local video to the Gemini Files API.

    If --sample-fps is set, re-encode the video at that frame rate first.
    This is the primary way to control how many frames Gemini receives:
    a lower sample-fps means fewer frames processed and lower token cost.
    """
    src = video_path

    if args.sample_fps:
        tmp = tempfile.NamedTemporaryFile(suffix=".mp4", delete=False)
        resample_video(src, args.sample_fps, tmp.name)
        src = tmp.name
        print(f"    re-encoded to {args.sample_fps} fps -> {src}")

    file = client.files.upload(path=src)
    while file.state.name == "PROCESSING":
        time.sleep(5)
        file = client.files.get(name=file.name)
    return file


# ---------------------------------------------------------------------------
# Gemini query
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = (
    "Watch the provided video and answer the following question:\n\n"
    "{query_text}\n\n"
    "Return ONLY a JSON array of temporal intervals where the event occurs,\n"
    "each formatted as [start_seconds, end_seconds].\n"
    "Return [] if the event does not occur. No explanation.\n\n"
    "Example: [[12.5, 18.0], [45.0, 51.3]]"
)


def query_gemini(video_file, query_text: str) -> list:
    response = client.models.generate_content(
        model=args.model,
        contents=types.Content(parts=[
            types.Part(file_data=types.FileData(
                file_uri=video_file.uri, mime_type="video/mp4"
            )),
            types.Part(text=PROMPT_TEMPLATE.format(query_text=query_text)),
        ]),
        config=types.GenerateContentConfig(
            temperature=0,
            max_output_tokens=512,
        ),
    )
    raw = response.text.strip()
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
        url  = video["url"]
        path = video_path_for(video)
        print(f"\n{video['video_name']}  ({url})")

        if not Path(path).exists():
            print(f"  SKIP - video not found at {path}")
            video_file = None
        else:
            try:
                video_file = upload_video(path)
                print(f"  Uploaded -> {video_file.uri}")
            except Exception as e:
                print(f"  Upload failed: {e}")
                video_file = None

        for query in video["queries"]:
            qid         = query["query_id"]
            is_negative = "negative" in query.get("query_types", [])
            gt          = get_gt_intervals(query)

            if video_file:
                try:
                    pred = query_gemini(video_file, query["query_text"])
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
