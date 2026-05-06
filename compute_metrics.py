#!/usr/bin/env python3
"""
compute_metrics.py

Per-query metric computation over all normalized prediction files.

Metrics:
  ALL queries        : MAE, OBO, Pearson  (counting: len(intervals))
  Positive queries   : mIoU, Recall@0.5, F1@0.5
  Negative queries   : FPR, Rejection Rate
"""

import json
import math
from pathlib import Path

DATA_DIR   = Path(__file__).parent
NORM_DIR   = DATA_DIR / "normalized"
OUT_PATH   = DATA_DIR / "metrics_results.json"

Interval = tuple  # (start, end)


# ---------------------------------------------------------------------------
# Metric functions (per-query, then averaged)
# ---------------------------------------------------------------------------

def mae(results):
    predictions, targets = zip(*results)
    return sum(abs(p - t) for p, t in zip(predictions, targets)) / len(predictions)


def obo(results):
    predictions, targets = zip(*results)
    return sum(abs(p - t) <= 1 for p, t in zip(predictions, targets)) / len(predictions)


def pearson(results):
    predictions, targets = zip(*results)
    n = len(predictions)
    if n < 2:
        return 0.0
    mean_p = sum(predictions) / n
    mean_t = sum(targets) / n
    cov    = sum((p - mean_p) * (t - mean_t) for p, t in zip(predictions, targets))
    std_p  = math.sqrt(sum((p - mean_p) ** 2 for p in predictions))
    std_t  = math.sqrt(sum((t - mean_t) ** 2 for t in targets))
    if std_p == 0 or std_t == 0:
        return 0.0
    return cov / (std_p * std_t)


def tiou(pred: Interval, gt: Interval) -> float:
    intersection = max(0.0, min(pred[1], gt[1]) - max(pred[0], gt[0]))
    union = (pred[1] - pred[0]) + (gt[1] - gt[0]) - intersection
    return intersection / union if union > 0 else 0.0


def mean_tiou(results):
    """Per-query: avg best-match tIoU per GT interval, then macro-average."""
    scores = []
    for predictions, targets in results:
        if not targets:
            continue
        query_score = sum(
            max((tiou(p, t) for p in predictions), default=0.0)
            for t in targets
        ) / len(targets)
        scores.append(query_score)
    return sum(scores) / len(scores) if scores else 0.0


def recall_at_tiou(results, threshold=0.5):
    scores = []
    for predictions, targets in results:
        if not targets:
            continue
        recalled = sum(any(tiou(p, t) >= threshold for p in predictions) for t in targets)
        scores.append(recalled / len(targets))
    return sum(scores) / len(scores) if scores else 0.0


def f1_at_tiou(results, threshold=0.5):
    """Per-query greedy F1, then macro-average."""
    f1_scores = []
    for predictions, targets in results:
        if not targets and not predictions:
            f1_scores.append(1.0)
            continue
        if not targets or not predictions:
            f1_scores.append(0.0)
            continue
        matched_targets = set()
        matched_preds   = set()
        for i, p in enumerate(predictions):
            for j, t in enumerate(targets):
                if j not in matched_targets and tiou(p, t) >= threshold:
                    matched_preds.add(i)
                    matched_targets.add(j)
                    break
        tp        = len(matched_preds)
        precision = tp / len(predictions)
        recall    = tp / len(targets)
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        f1_scores.append(f1)
    return sum(f1_scores) / len(f1_scores) if f1_scores else 0.0


def rejection_rate(results):
    """Fraction of negative queries where model correctly predicts empty."""
    neg = [pred_empty for pred_empty, _ in results]
    return sum(neg) / len(neg) if neg else 0.0


def false_positive_rate(results):
    """Fraction of negative queries where model incorrectly predicts intervals."""
    neg = [not pred_empty for pred_empty, _ in results]
    return sum(neg) / len(neg) if neg else 0.0


def rejection_f1(rej_rate: float, pos_coverage: float) -> float:
    """Harmonic mean of rejection recall (on negatives) and positive coverage.

    Penalizes models that trivially reject everything: such a model has
    pos_coverage = 0, driving RejF1 to 0 even if rej_rate = 1.
    """
    if rej_rate + pos_coverage == 0:
        return 0.0
    return 2 * rej_rate * pos_coverage / (rej_rate + pos_coverage)


# ---------------------------------------------------------------------------
# Per-file computation
# ---------------------------------------------------------------------------

def compute(records: list) -> dict:
    counting_results  = []  # (pred_count, gt_count) — all queries
    positive_results  = []  # (pred_intervals, gt_intervals) — is_negative=False
    negative_results  = []  # (pred_empty, True) — is_negative=True

    for r in records:
        gt   = [tuple(x) for x in r.get("gt_intervals",   [])]
        pred = [tuple(x) for x in r.get("pred_intervals", [])]
        is_neg = r.get("is_negative", False)

        counting_results.append((len(pred), len(gt)))

        if is_neg:
            negative_results.append((len(pred) == 0, True))
        else:
            positive_results.append((pred, gt))

    metrics = {
        "n_total":    len(records),
        "n_positive": len(positive_results),
        "n_negative": len(negative_results),
    }

    # Counting metrics (all queries)
    if counting_results:
        metrics["MAE"]     = round(mae(counting_results),     4)
        metrics["OBO"]     = round(obo(counting_results),     4)
        metrics["Pearson"] = round(pearson(counting_results), 4)

    # Temporal metrics (positive queries only)
    if positive_results:
        metrics["mIoU"]        = round(mean_tiou(positive_results),        4)
        metrics["Recall@0.5"]  = round(recall_at_tiou(positive_results),   4)
        metrics["F1@0.5"]      = round(f1_at_tiou(positive_results),       4)

    # Negative query metrics
    if negative_results:
        metrics["RejectionRate"] = round(rejection_rate(negative_results),    4)
        metrics["FPR"]           = round(false_positive_rate(negative_results), 4)

    # Rejection F1: combines rejection recall (on negatives) with positive
    # coverage so models that always output [] cannot game the score.
    if negative_results and positive_results:
        pos_empty    = sum(1 for pred, _ in positive_results if len(pred) == 0)
        pos_coverage = 1 - pos_empty / len(positive_results)
        metrics["PosCoverage"] = round(pos_coverage, 4)
        metrics["RejF1"]       = round(
            rejection_f1(metrics["RejectionRate"], pos_coverage) * 100, 2
        )

    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    files = sorted(NORM_DIR.glob("*.json"))
    if not files:
        print(f"No files found in {NORM_DIR}")
        return

    all_results = {}

    for path in files:
        records = json.load(open(path, encoding="utf-8"))
        model   = records[0]["model"] if records else path.stem
        metrics = compute(records)
        all_results[model] = metrics
        print(f"\n=== {model} ===")
        for k, v in metrics.items():
            print(f"  {k:<16} {v}")

    # Save JSON
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"\n[Saved] {OUT_PATH}")

    # Print comparison table
    models  = list(all_results.keys())
    metric_keys = ["MAE", "OBO", "Pearson", "mIoU", "Recall@0.5", "F1@0.5",
                   "RejectionRate", "PosCoverage", "RejF1", "FPR"]

    col_w = max(len(m) for m in models) + 2
    header = f"{'Metric':<16}" + "".join(f"{m:>{col_w}}" for m in models)
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))
    for k in metric_keys:
        row = f"{k:<16}"
        for m in models:
            val = all_results[m].get(k, "N/A")
            row += f"{str(val):>{col_w}}"
        print(row)
    print("=" * len(header))


if __name__ == "__main__":
    main()
