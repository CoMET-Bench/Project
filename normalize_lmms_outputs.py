#!/usr/bin/env python3
"""
normalize_lmms_outputs.py

Convert InternVL / Qwen3-VL prediction files produced by lmms-eval into
the normalized format consumed by ``compute_metrics.py``.

Use this script when you have run an open-source VLM through lmms-eval
(or a similar pipeline) and want to score the predictions on this
benchmark.  It supports three input formats (auto-detected):

1. ``lmms-jsonl``   - merged lmms-eval samples, e.g.
                       ``merged_samples_<task>.jsonl``.  Pass ``--index``
                       with the matching benchmark JSONL/JSON to populate
                       ``query_id``, ``video_url``, and ``query_text``.
2. ``package-json`` - a JSON list with ``ground_truth`` and ``prediction``
                       fields per record.
3. ``normalized-json`` - an existing normalized JSON file, re-sanitized
                       and rewritten under a new model label.

Output schema (matches ``run_gpt.py`` / ``run_gemini.py`` outputs):

    {
      "query_id":      "<video_name>_q000",
      "model":         "InternVL-38B",
      "video_url":     "https://...",
      "query_text":    "...",
      "gt_intervals":  [[start, end], ...],
      "pred_intervals":[[start, end], ...],
      "is_negative":   false
    }

Recommended commands
--------------------

Normalize an lmms-eval sample file using the benchmark annotations as the
index, then immediately compute metrics:

    python normalize_lmms_outputs.py \\
        --samples /path/to/merged_samples_<task>.jsonl \\
        --index data/annotations.json \\
        --model InternVL-38B \\
        --out normalized/normalized_internvl_38b.json \\
        --metrics-out metrics_results.json

Re-normalize an existing normalized file under a different model label:

    python normalize_lmms_outputs.py \\
        --samples normalized/old.json \\
        --model Qwen3VL-30B \\
        --out normalized/normalized_qwen3vl_30b.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal


InputFormat = Literal["auto", "lmms-jsonl", "package-json", "normalized-json"]
InvalidPolicy = Literal["drop", "error"]
Interval = tuple[float, float]

MODEL_LABELS = {
    "internvl8b":   "InternVL-8B",
    "internvl38b":  "InternVL-38B",
    "qwen3vl8b":    "Qwen3VL-8B",
    "qwen3vl30b":   "Qwen3VL-30B",
}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Normalize InternVL / Qwen3-VL predictions to the eval schema.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--samples", type=Path, required=True,
        help="Saved prediction file: lmms JSONL, package samples JSON, or normalized JSON.",
    )
    parser.add_argument(
        "--model", required=True,
        help="Model label, e.g. InternVL-8B, InternVL-38B, Qwen3VL-8B, Qwen3VL-30B.",
    )
    parser.add_argument(
        "--out", type=Path, required=True,
        help="Output path for the normalized JSON consumed by compute_metrics.py.",
    )
    parser.add_argument(
        "--index", type=Path, default=None,
        help="Optional benchmark annotations file (JSON or JSONL) used to fill in "
             "query_id, video_url, video_name, and query_text for lmms-jsonl inputs.",
    )
    parser.add_argument(
        "--input-format",
        choices=("auto", "lmms-jsonl", "package-json", "normalized-json"),
        default="auto",
        help="Input file format. Default: auto-detect from extension and fields.",
    )
    parser.add_argument(
        "--invalid-intervals", choices=("drop", "error"), default="drop",
        help="Drop malformed intervals with a warning count, or fail fast. Default: drop.",
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Optional maximum number of records to normalize (smoke test).",
    )
    parser.add_argument(
        "--metrics-out", type=Path, default=None,
        help="Optional metrics JSON path. If set, runs compute_metrics.py after normalization.",
    )
    parser.add_argument(
        "--compute-metrics", type=Path,
        default=Path(__file__).with_name("compute_metrics.py"),
        help="Path to compute_metrics.py (only used with --metrics-out).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Model label normalization
# ---------------------------------------------------------------------------

def compact_label(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def normalize_model_label(label: str) -> str:
    compact = compact_label(label)
    if compact in MODEL_LABELS:
        return MODEL_LABELS[compact]
    if "internvl" in compact and "38b" in compact:
        return "InternVL-38B"
    if "internvl" in compact and "8b" in compact:
        return "InternVL-8B"
    if ("qwen3vl" in compact or "qwenvl3" in compact) and "30b" in compact:
        return "Qwen3VL-30B"
    if ("qwen3vl" in compact or "qwenvl3" in compact) and "8b" in compact:
        return "Qwen3VL-8B"
    return label


# ---------------------------------------------------------------------------
# Interval validation
# ---------------------------------------------------------------------------

def finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def to_interval(value: Any) -> Interval | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        return None
    start, end = value
    if not finite_number(start) or not finite_number(end):
        return None
    start_f = float(start)
    end_f = float(end)
    if end_f < start_f:
        return None
    return start_f, end_f


def sanitize_intervals(
    values: Any, *, field: str, row_index: int,
    policy: InvalidPolicy, stats: dict[str, int],
) -> list[list[float]]:
    if values in (None, ""):
        return []
    if not isinstance(values, list):
        if policy == "error":
            raise ValueError(f"row {row_index}: {field} must be a list")
        stats[f"{field}_malformed_lists"] += 1
        return []

    clean: list[list[float]] = []
    for value in values:
        interval = to_interval(value)
        if interval is None:
            if policy == "error":
                raise ValueError(f"row {row_index}: malformed interval in {field}")
            stats[f"{field}_dropped_intervals"] += 1
            continue
        clean.append([interval[0], interval[1]])
    return clean


# ---------------------------------------------------------------------------
# Input loading
# ---------------------------------------------------------------------------

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"{path}: line {line_number} is not a JSON object")
            rows.append(row)
    return rows


def load_json_list(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a JSON list")
    if any(not isinstance(row, dict) for row in data):
        raise ValueError(f"{path} must contain only JSON objects")
    return data


def detect_format(path: Path, requested: InputFormat) -> InputFormat:
    if requested != "auto":
        return requested
    if path.suffix.lower() == ".jsonl":
        return "lmms-jsonl"
    rows = load_json_list(path)
    if not rows:
        return "package-json"
    first = rows[0]
    if {"gt_intervals", "pred_intervals", "is_negative"}.issubset(first):
        return "normalized-json"
    return "package-json"


# ---------------------------------------------------------------------------
# Index helpers (for lmms-jsonl inputs)
# ---------------------------------------------------------------------------

def load_index(path: Path | None) -> list[dict[str, Any]]:
    """
    Load the benchmark annotations as a flat list of per-query records.

    Accepts either:
      * the JSONL exported by an lmms-eval task harness (one row per query); or
      * the per-video JSON used elsewhere in this repo (one row per video,
        each with a `queries` list).  Per-video rows are flattened into
        per-query rows so doc_id-based lookup works.
    """
    if path is None:
        return []

    if path.suffix.lower() == ".jsonl":
        return load_jsonl(path)

    data = load_json_list(path)
    if not data:
        return []

    first = data[0]
    if "queries" in first and isinstance(first["queries"], list):
        flat: list[dict[str, Any]] = []
        for video in data:
            for query in video.get("queries", []):
                flat.append({
                    "query_id":   query.get("query_id"),
                    "query_text": query.get("query_text"),
                    "video_url":  video.get("url"),
                    "video_name": video.get("video_name"),
                })
        return flat
    return data


def index_meta_for_row(
    row: dict[str, Any], index_rows: list[dict[str, Any]], row_index: int,
) -> dict[str, Any]:
    doc_id = row.get("doc_id")
    if isinstance(doc_id, int) and 0 <= doc_id < len(index_rows):
        return index_rows[doc_id]
    if row_index < len(index_rows):
        return index_rows[row_index]
    return {}


# ---------------------------------------------------------------------------
# Field extraction
# ---------------------------------------------------------------------------

def parse_json_interval_text(text: Any) -> list[Any]:
    if not isinstance(text, str):
        return []
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return []
    return parsed if isinstance(parsed, list) else []


def interval_payload_from_lmms(row: dict[str, Any]) -> tuple[Any, Any, bool]:
    """Pull pred/gt intervals from an lmms-eval sample row."""
    for key in ("precision", "precision_at_tiou", "mean_tiou",
                "recall", "recall_at_tiou", "f1"):
        payload = row.get(key)
        if isinstance(payload, list) and len(payload) >= 2:
            pred = payload[0]
            gt = payload[1]
            is_negative = bool(payload[2]) if len(payload) >= 3 else not bool(gt)
            return pred, gt, is_negative

    gt = parse_json_interval_text(row.get("target"))
    pred = parse_json_interval_text(row.get("filtered_resps"))
    return pred, gt, not bool(gt)


def query_index_from_doc_id(doc_id: Any) -> int | None:
    if isinstance(doc_id, int):
        return doc_id
    if isinstance(doc_id, str):
        match = re.search(r"(?:^|_)(\d+)$", doc_id)
        if match:
            return int(match.group(1))
    return None


def fallback_query_id(model_label: str, output_index: int) -> str:
    prefix = compact_label(model_label) or "model"
    return f"{prefix}_q{output_index:06d}"


def identity_fields(
    row: dict[str, Any], meta: dict[str, Any],
    *, model_label: str, output_index: int,
) -> tuple[str, str, str, str]:
    """Return (query_id, video_url, video_name, query_text) for a row."""
    video_url = str(row.get("video_url") or meta.get("video_url") or "")
    video_name = str(row.get("video_name") or meta.get("video_name") or "")
    query_text = str(
        row.get("query_text") or row.get("query")
        or meta.get("query_text") or meta.get("query") or ""
    )
    fallback = fallback_query_id(model_label, output_index)
    query_id = str(row.get("query_id") or meta.get("query_id") or "")
    if not query_id:
        # Best-effort: <video_name>_q<NNN> (matches the dataset's id format)
        query_index = (
            row.get("query_idx") if isinstance(row.get("query_idx"), int)
            else query_index_from_doc_id(meta.get("doc_id"))
        )
        if video_name and query_index is not None:
            query_id = f"{video_name}_q{query_index:03d}"
        else:
            query_id = fallback
    return query_id, video_url, video_name, query_text


# ---------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------

def normalize_records(
    rows: list[dict[str, Any]], *, index_rows: list[dict[str, Any]],
    input_format: InputFormat, model_label: str,
    invalid_policy: InvalidPolicy, limit: int | None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    stats = {
        "records_read": 0,
        "records_written": 0,
        "gt_intervals_malformed_lists": 0,
        "gt_intervals_dropped_intervals": 0,
        "pred_intervals_malformed_lists": 0,
        "pred_intervals_dropped_intervals": 0,
    }
    output: list[dict[str, Any]] = []

    for index, row in enumerate(rows):
        if limit is not None and len(output) >= limit:
            break
        stats["records_read"] += 1

        if input_format == "lmms-jsonl":
            pred_raw, gt_raw, is_negative = interval_payload_from_lmms(row)
        elif input_format == "package-json":
            pred_raw = row.get("prediction", [])
            gt_raw = row.get("ground_truth", [])
            is_negative = bool(row.get("is_negative", len(gt_raw or []) == 0))
        elif input_format == "normalized-json":
            pred_raw = row.get("pred_intervals", [])
            gt_raw = row.get("gt_intervals", [])
            is_negative = bool(row.get("is_negative", len(gt_raw or []) == 0))
        else:
            raise ValueError(f"Unsupported input format: {input_format}")

        gt_intervals = sanitize_intervals(
            gt_raw, field="gt_intervals", row_index=index,
            policy=invalid_policy, stats=stats,
        )
        pred_intervals = sanitize_intervals(
            pred_raw, field="pred_intervals", row_index=index,
            policy=invalid_policy, stats=stats,
        )
        meta = index_meta_for_row(row, index_rows, index) if input_format == "lmms-jsonl" else {}
        query_id, video_url, video_name, query_text = identity_fields(
            row, meta, model_label=model_label, output_index=len(output),
        )

        output.append({
            "query_id":       query_id,
            "model":          model_label,
            "video_url":      video_url,
            "video_name":     video_name,
            "query_text":     query_text,
            "gt_intervals":   gt_intervals,
            "pred_intervals": pred_intervals,
            "is_negative":    bool(is_negative),
        })

    stats["records_written"] = len(output)
    return output, stats


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run_compute_metrics(script: Path, normalized_path: Path, metrics_path: Path) -> None:
    cmd = [sys.executable, str(script), str(normalized_path), "--output", str(metrics_path)]
    print("+", " ".join(shlex.quote(p) for p in cmd))
    subprocess.run(cmd, check=True)


def main() -> int:
    args = parse_args()
    model_label = normalize_model_label(args.model)

    if not args.samples.exists():
        raise SystemExit(f"Samples file not found: {args.samples}")

    input_format = detect_format(args.samples, args.input_format)
    rows = load_jsonl(args.samples) if input_format == "lmms-jsonl" else load_json_list(args.samples)
    index_rows = load_index(args.index)

    normalized, stats = normalize_records(
        rows,
        index_rows=index_rows,
        input_format=input_format,
        model_label=model_label,
        invalid_policy=args.invalid_intervals,
        limit=args.limit,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        json.dump(normalized, handle, indent=2, ensure_ascii=False)

    print(f"Input format: {input_format}")
    print(f"Model label:  {model_label}")
    print(f"Output:       {args.out}")
    print(json.dumps(stats, indent=2))

    if args.metrics_out is not None:
        run_compute_metrics(args.compute_metrics, args.out, args.metrics_out)
        print(f"Metrics:      {args.metrics_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
