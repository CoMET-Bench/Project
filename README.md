# CoMET-Bench Evaluation Toolkit

Reference evaluation code for **CoMET-Bench**, a video-language benchmark for
temporal event counting and localization. This repository accompanies an
**anonymous submission** and is provided to support reproducibility of the
reported results.

The benchmark contains **600 videos** and **2,789 queries** spanning five
domains (Sports, Life Record, TV/Movie, Knowledge, Surveillance). Every query
asks a model to count how many times a described event occurs and to localize
each occurrence as a temporal interval. Roughly 27% of the queries are
*negative* (the event does not occur) — models must explicitly answer with the
empty interval list `[]` for those.

The repository ships:

| File | Purpose |
|---|---|
| `run_gpt.py` | Inference for GPT-family models (frame-based, OpenAI API). |
| `run_gemini.py` | Inference for Gemini models (native video upload, Gemini API). |
| `run_qwen3vl.py` | Inference for Qwen3-VL Instruct models (Hugging Face Transformers + `qwen-vl-utils`). |
| `run_internvl.py` | Inference for InternVL3.5 models (Hugging Face Transformers + `decord`). |
| `normalize_lmms_outputs.py` | (Optional) Convert predictions emitted by `lmms-eval` into the evaluation schema. |
| `compute_metrics.py` | Compute MAE / OBO / Pearson / mIoU / Recall@0.5 / F1@0.5 / RejectionRate / FPR / RejF1. |
| `requirements.txt` | Python dependencies. |
| `normalized/` | Where each runner writes its prediction file; `compute_metrics.py` reads from here. |

All four `run_*.py` scripts emit the **same JSON schema**, so you can mix
closed-source and open-source models freely.

---

## 1. Download the dataset

The dataset (annotations and 600 videos) is hosted on the Hugging Face Hub.
Download the full repository into the working directory:

```bash
pip install huggingface_hub
hf download CoMET-Bench/CoMET-Bench --repo-type dataset --local-dir .
```

After the download finishes you should have:

```
data/annotations.json    # 600 video records, 2,789 queries with timestamped GT
videos/                  # 600 .mp4 files; each filename equals its `video_name`
README.md                # the dataset card (separate from this evaluation README)
```

Each annotation record looks like:

```json
{
  "url":        "https://www.youtube.com/watch?v=czqB8I4-BQY",
  "video_name": "czqB8I4-BQY",
  "title":      "...",
  "topic":      "Life Record",
  "duration":   3173,
  "queries": [
    {
      "query_id":   "czqB8I4-BQY_q000",
      "query_text": "...",
      "query_types": ["bounded", "synchronous"],
      "annotations": [
        {"start_timestamp": "00:00:25", "end_timestamp": "00:00:31", "notes": ""}
      ]
    }
  ]
}
```

Every runner locates the local mp4 from each record's `video_name` field, so
the directory layout above just works.

---

## 2. Set up the environment

Install Python dependencies:

```bash
pip install -r requirements.txt
```

For the open-source VLM runners (`run_qwen3vl.py`, `run_internvl.py`) you
also need a CUDA-enabled PyTorch build matched to your hardware. Install it
**first**, following the official instructions at
<https://pytorch.org/get-started/>, and then install the rest of
`requirements.txt`.

Export API credentials for the closed-source runners you intend to use:

```bash
export OPENAI_API_KEY=sk-...      # for run_gpt.py
export GEMINI_API_KEY=...         # for run_gemini.py
```

---

## 3. Run model inference

### Common output schema

Every runner writes a single JSON file to `normalized/` with the per-record
schema below. This is exactly what `compute_metrics.py` consumes.

```json
{
  "query_id":       "<video_name>_q<NNN>",
  "model":          "<model label>",
  "video_url":      "<source URL>",
  "video_name":     "<filename stem>",
  "query_text":     "<natural-language query>",
  "gt_intervals":   [[start, end], ...],
  "pred_intervals": [[start, end], ...],
  "is_negative":    true
}
```

Intervals are pairs of seconds. Predictions for negative queries should be
`[]`.

### Frame budget

All four runners default to **128 frames per video** as a balanced
starting point that fits on a single 24 GB GPU for the open-source models
and stays within typical API token budgets for the closed-source ones.
Override with the corresponding flag if you have a different compute
profile:

| Runner | Frame-budget flag | Default |
|---|---|---|
| `run_gpt.py` | `--max-frames` | `128` |
| `run_gemini.py` | `--sample-fps` (re-encode) | none (Gemini samples natively) |
| `run_qwen3vl.py` | `--max-frames` | `128` |
| `run_internvl.py` | `--num-segments` | `128` |

### Common prompt

Every runner uses the same query template:

```
Watch the provided video and answer the following question:

{query_text}

Return ONLY a JSON array of temporal intervals where the event occurs,
each formatted as [start_seconds, end_seconds].
Return [] if the event does not occur. No explanation.

Example: [[12.5, 18.0], [45.0, 51.3]]
```

### `run_gpt.py` — GPT family (OpenAI API)

GPT does not accept video files directly. The script samples frames from each
local mp4, base64-encodes each frame as a JPEG, and labels it with its
timestamp.

```bash
python run_gpt.py --model gpt-4o          # defaults: --fps 1 --max-frames 128
python run_gpt.py --model gpt-5  --max-frames 256   # send more frames
```

Important flags: `--fps`, `--max-frames` (default `128`), `--video-dir`,
`--data`, `--out`.

### `run_gemini.py` — Gemini family (Gemini API)

Gemini accepts videos natively through the Files API. The script uploads each
local mp4, waits for processing, then issues the query against the file URI.

```bash
python run_gemini.py --model gemini-2.0-flash
python run_gemini.py --model gemini-1.5-pro --sample-fps 0.5
```

`--sample-fps` (optional) re-encodes the video with `ffmpeg` at a lower fps
before upload to reduce token / latency cost on long videos.

### `run_qwen3vl.py` — Qwen3-VL Instruct (Hugging Face)

Loads a Qwen3-VL Instruct checkpoint via `transformers` and uses the official
`qwen-vl-utils` helper for video preprocessing. All sampling is delegated to
`qwen-vl-utils`, which handles frame extraction, image tiling, and pixel
budgets.

```bash
python run_qwen3vl.py --model Qwen/Qwen3-VL-8B-Instruct           # default: 128 frames
python run_qwen3vl.py --model Qwen/Qwen3-VL-30B-A3B-Instruct \
                      --max-frames 64                              # smaller-GPU override
```

Important flags:

- `--max-frames` (default `128`) — hard cap on frames per video. Lower this
  on small GPUs to reduce VRAM / latency.
- `--fps` (default `1.0`) — target sampling rate.
- `--max-pixels` (default `602112`) — per-frame pixel budget.
- `--device-map` (default `auto`) and `--dtype` (default `auto`).

### `run_internvl.py` — InternVL3.5 (Hugging Face)

Loads an InternVL3.5 checkpoint via `transformers` and follows the official
quick-start pattern from the InternVL3.5 model card: it samples N frames per
video with `decord`, applies the dynamic image tiling preprocessing the model
expects, and issues one `model.chat()` call per query with a
`Frame{i}: <image>\n` prefix so the model can reason temporally.

```bash
python run_internvl.py --model OpenGVLab/InternVL3_5-8B            # default: 128 frames
python run_internvl.py --model OpenGVLab/InternVL3_5-38B \
                       --num-segments 32                            # smaller-GPU override
```

Important flags:

- `--num-segments` (default `128`) — number of frames sampled per video.
  Lower this on small GPUs to reduce VRAM / latency.
- `--max-num` (default `1`) — maximum image tiles per frame; raise for
  higher fidelity at the cost of VRAM and latency.
- `--input-size` (default `448`) — per-tile resolution.
- `--device-map` (default `auto`) and `--dtype` (default `bfloat16`).

### Optional: drive open-source VLMs through `lmms-eval`

If you prefer the well-tested `lmms-eval` adapters over the standalone
runners above, configure an `lmms-eval` task that emits one JSON record per
query (with `target` set to the JSON list of GT intervals and
`filtered_resps` set to the model's parsed response). Then convert the
resulting JSONL with `normalize_lmms_outputs.py`:

```bash
python normalize_lmms_outputs.py \
  --samples /path/to/merged_samples_<task>.jsonl \
  --index   data/annotations.json \
  --model   InternVL-38B \
  --out     normalized/normalized_internvl_38b.json
```

`--index data/annotations.json` lets the normalizer recover the correct
`query_id`, `video_url`, `video_name`, and `query_text` for every record.

`normalize_lmms_outputs.py` also accepts:
- a list-of-objects JSON with `ground_truth` and `prediction` fields
  (`--input-format package-json`), and
- an existing normalized JSON, which gets re-validated and re-labelled
  (`--input-format normalized-json`).

---

## 4. Compute metrics

Once at least one `normalized/*.json` file is present, run:

```bash
python compute_metrics.py
```

The script evaluates every JSON file under `normalized/`, prints a
side-by-side comparison table to stdout, and writes the full per-model
results to `metrics_results.json`.

### Metric definitions

| Metric | Slice | Description |
|---|---|---|
| **MAE** | All queries | Mean absolute error between predicted and ground-truth event counts. |
| **OBO** | All queries | Off-by-one accuracy: fraction of queries with `|pred − gt| ≤ 1`. |
| **Pearson** | All queries | Pearson correlation between predicted and ground-truth counts. |
| **mIoU** | Positive | Mean temporal IoU (best-match per GT interval, macro-averaged). |
| **Recall@0.5** | Positive | Fraction of GT intervals recalled at tIoU ≥ 0.5 (macro-averaged). |
| **F1@0.5** | Positive | Greedy temporal F1 at tIoU ≥ 0.5 (macro-averaged). |
| **RejectionRate** | Negative | Fraction of negative queries answered correctly with `[]`. |
| **FPR** | Negative | Fraction of negative queries where the model predicts intervals. |
| **PosCoverage** | Positive | Fraction of positive queries that received any predicted interval. |
| **RejF1** | Both | Harmonic mean of `RejectionRate` and `PosCoverage`. Penalizes "always reject" baselines. |

A query is *positive* if `is_negative == false`, *negative* otherwise.

---

## 5. Reproducing the paper

For each model reported in the paper:

1. Run the matching `run_*.py` (or use `lmms-eval` followed by
   `normalize_lmms_outputs.py`).
2. Make sure the resulting JSON ends up under `normalized/`.
3. Run `python compute_metrics.py`.

The numbers in `metrics_results.json` should match those in the paper's main
results table up to API-side and seed-induced stochasticity.

---

## License

The code in this repository is released for review and reproducibility under
the terms described in the accompanying paper. The dataset itself is
distributed under
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) on the
Hugging Face Hub.
