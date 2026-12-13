# VoC Insight-Extractor

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-Apache%202.0-green)

**Turn raw customer-support emails into schema-validated JSON insights with small, locally run Qwen3 models, and measure how good those models really are.**

`voc-pipeline` is an end-to-end, config-driven toolkit. It builds the training set, fine-tunes Qwen3 with LoRA (Unsloth + TRL), runs local inference, and evaluates predictions with deterministic field metrics plus an LLM judge (NVIDIA NIM). Everything is exposed through one CLI: `voc`.

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Configuration](#configuration)
- [Results](#results)
- [Architecture / Design](#architecture--design)
- [Challenges & Decisions](#challenges--decisions)
- [Future Improvements](#future-improvements)
- [License](#license)
- [Acknowledgements](#acknowledgements)

---

## Overview

**Problem.** Support inboxes mix billing disputes, outages, security reports, feature requests and plenty of noise (auto-replies, thank-yous). Routing and prioritising them needs structured fields such as category, urgency, sentiment and intent. Calling a large general-purpose LLM for every email is slow, costly and hard to keep inside a strict output schema.

**Solution.** VoC Insight-Extractor distils a large teacher LLM into small student models. Qwen3 models (0.6B, 1.7B and 4B-Instruct-2507) are fine-tuned with LoRA to read one email and emit exactly one JSON object that validates against a Pydantic schema. The pipeline then audits each student on a held-out test split with field-level metrics and an LLM judge.

**Key value**

- Small models designed for a single 16 GB GPU (the notebooks run on a free Colab T4).
- Strict, machine-readable output: every prediction is parsed and validated against the schema, and validity rates are reported.
- Reproducible and resumable: seeded splits, config snapshots, per-sample result files, safe resume after interruption.
- An evaluation harness that goes beyond exact match: an LLM judge checks summary faithfulness, aspect equivalence, cause grounding and whether a classification is defensible even when it differs from the reference label.
- Measured on 276 held-out emails: all three models returned valid JSON every time, never missed urgency by more than one level, and matched the reference category 91-93% of the time (see [Results](#results)).

---

### Output schema

Every prediction is one JSON object with these fields:

| Field | Type | Constraints / meaning |
|---|---|---|
| `is_actionable` | bool | `false` for non-tickets (auto-replies, out-of-office, spam, pure thank-yous) |
| `summary` | str | 20-350 chars, factual, grounded in the email, no PII |
| `sentiment` | enum | `positive`, `negative`, `neutral`, `mixed` |
| `category` | enum | `billing`, `technical`, `account`, `security`, `compliance`, `order_shipping`, `feature_request`, `sales`, `marketing`, `general` |
| `intent` | enum | `complaint`, `request`, `inquiry`, `suggestion`, `praise`, `other` |
| `aspect` | str \| null | 2-100 chars; the product, feature or plan discussed |
| `urgency` | int | 1-5, rated by issue severity, not by customer tone |
| `reported_cause` | str \| null | max 300 chars; only a cause the customer explicitly states |
| `entities` | list[str] | up to 5 identifiers quoted verbatim (order IDs, error codes, dates, amounts) |

Illustrative example:

```text
Subject: Double charge on my invoice
Body: I was billed twice for order #A-10293 on 4 March ($49.99 each). Please refund the duplicate charge.
```

```json
{
  "is_actionable": true,
  "summary": "Customer reports being charged twice for order #A-10293 on 4 March and asks for the duplicate $49.99 charge to be refunded.",
  "sentiment": "negative",
  "category": "billing",
  "intent": "complaint",
  "aspect": "invoice",
  "urgency": 3,
  "reported_cause": null,
  "entities": ["#A-10293", "4 March", "$49.99"]
}
```

---

### Data lineage

- **Source emails:** [`Prady06/customer-support-tickets`](https://huggingface.co/datasets/Prady06/customer-support-tickets), filtered to English only, then a random sample of 5,000 emails.
- **Teacher labels:** each email was sent one at a time to DeepSeek-V4-Pro through NVIDIA NIM to generate the structured insights. This labeling script is separate from this package and is not part of this repository yet.
- **Synthetic samples:** the training set also contains 500 synthetic non-actionable samples (out-of-office replies, auto-replies, thank-yous).
- **Split:** 85 % train / 10 % validation / 5 % test (seed `3407`), de-duplicated by email text before splitting.

---

### Published artifacts

| Artifact | Hugging Face repo |
|---|---|
| Fine-tuned Qwen3-0.6B | [`AbhishekG711/Qwen3-0.6B-Insight-Extractor`](https://huggingface.co/AbhishekG711/Qwen3-0.6B-Insight-Extractor) |
| Fine-tuned Qwen3-1.7B | [`AbhishekG711/Qwen3-1.7B-Insight-Extractor`](https://huggingface.co/AbhishekG711/Qwen3-1.7B-Insight-Extractor) |
| Fine-tuned Qwen3-4B-Instruct-2507 | [`AbhishekG711/Qwen3-4B-Instruct-2507-Insight-Extractor`](https://huggingface.co/AbhishekG711/Qwen3-4B-Instruct-2507-Insight-Extractor) |
| Raw dataset | [`AbhishekG711/raw_support_tickets`](https://huggingface.co/datasets/AbhishekG711/raw_support_tickets) |
| Processed dataset (train/val/test) | [`AbhishekG711/processed_support_tickets`](https://huggingface.co/datasets/AbhishekG711/processed_support_tickets) |

---

## Features

- **Config-driven CLI**: `voc train | infer | evaluate | judge`. YAML configs are validated by Pydantic v2 (`extra="forbid"` catches typos) and can be overridden from the command line with `--set key=value`.
- **Validated data pipeline**: schema validation of raw tickets and teacher insights with a bad-row budget, strict 1:1 merge on `ticket_id`, de-duplication by email text, seeded train/val/test split, optional Hub publishing.
- **Leak-aware splits**: duplicates are removed before splitting, the split label is stored with the processed data, and evaluation refuses to re-split local data.
- **Efficient LoRA fine-tuning**: Unsloth + TRL `SFTTrainer`, completion-only loss, 8-bit AdamW, Unsloth gradient checkpointing, automatic bf16/fp16 selection, gradient accumulation to reach the global batch size.
- **Training safeguards**: overlength filter with a drop-rate ceiling, loss-mask and EOS diagnostics, best-checkpoint selection by `eval_loss`, periodic generative JSON/schema-validity checks on validation samples, one-flag smoke-test mode (`--experiment`).
- **Local inference**: a single text or a CSV/JSON/JSONL/Parquet file in, JSONL out; deterministic greedy decoding with length-sorted, left-padded batches.
- **Resumable evaluation**: per-sample fsynced results, resume by run id, `--failed-only` reruns, config-drift protection, and end-to-end metrics that count failures as wrong.
- **LLM-as-a-judge**: async NIM client with multiple API keys, per-key and account-wide rate limits, `Retry-After` handling, retries with backoff and failed-sample recovery.
- **Structured logging**: rotating file logs with run / sample / provider context fields.

---

## Tech Stack

| Area | Technology |
|---|---|
| Language | Python >= 3.10 |
| Base models | Qwen3-0.6B, Qwen3-1.7B, Qwen3-4B-Instruct-2507 |
| Fine-tuning | Unsloth (LoRA), TRL `SFTTrainer`, Transformers, PyTorch |
| Data | Hugging Face Datasets, pandas, NumPy, PyArrow |
| Schemas and config | Pydantic v2, PyYAML, python-dotenv |
| Model / dataset hosting | `huggingface_hub` |
| LLM judge | OpenAI Python SDK against NVIDIA NIM (OpenAI-compatible), `asyncio` |
| Teacher | DeepSeek-V4-Pro via NVIDIA NIM |
| Judge model | `nvidia/nemotron-3.5-super-vl-120b-a12b` |
| Dev tooling | pytest, ruff, mypy |

---

## Project Structure

```text
voc-pipeline/
├── main.py                        # `python main.py ...`, same entry point as the `voc` command
├── pyproject.toml                 # metadata, extras (`train`, `dev`), `voc` console script, ruff/mypy/pytest config
├── .env.example                   # template for the environment variables
├── configs/
│   ├── training.yaml              # data source, LoRA, optimiser, checkpointing, Hub publishing, logging
│   ├── experiment.yaml            # overrides applied by `voc train --experiment` (smoke test)
│   ├── inference.yaml             # model location, generation settings, input text column
│   └── evaluation.yaml            # test split, model under test, retry policy, NIM judge
├── notebooks/                     # Google Colab notebooks (runnable on a free T4 GPU)
├── data/                          # created at runtime
│   ├── raw/                       # support_tickets.jsonl, ticket_insights.jsonl (inputs for a local build)
│   └── processed/                 # processed_dataset.jsonl (text, completion, split)
├── model/                         # fine-tuned model output, one folder per Hub repo name
├── results/<run-id>/              # evaluation and judge artifacts
├── logs/                          # rotating log files
└── src/
    ├── cli/
    │   ├── main.py                # parser, command dispatch, exit codes, top-level error handling
    │   ├── common.py              # shared CLI args (--set, --limit), run-id validation, exit-code mapping
    │   └── commands/              # train.py · infer.py · evaluate.py · judge.py
    ├── config/
    │   ├── base.py                # BaseConfig (extra="forbid"), PathConfig, apply_overrides
    │   ├── loader.py              # YAML + env + --set merging, config construction
    │   ├── finetuning.py          # FineTuningConfig (top-level training config)
    │   ├── data.py                # DataConfig, split fractions, quality thresholds
    │   ├── model.py               # ModelConfig, LoRAConfig, GenerationSettings
    │   ├── training.py            # TrainingConfig, GenerationEvalConfig, ExperimentConfig
    │   ├── inference.py           # InferenceSettings, InferenceConfig, model-location resolution
    │   ├── evaluation.py          # EvaluationConfig, NimProviderConfig, RetryConfig, TimeoutConfig
    │   ├── hub.py                 # HubConfig, repo-id helpers
    │   └── logging_config.py      # LoggingConfig
    ├── core/
    │   ├── schemas.py             # InsightFields / GeneratedInsight, enums, output parsing
    │   ├── prompts.py             # system prompt, user instruction, ChatPromptBuilder
    │   ├── constants.py           # defaults, exit codes, resume-invariant keys
    │   ├── exceptions.py          # VoCPipelineError hierarchy, provider error types
    │   └── types.py               # GenerationRequest / GenerationOutput, type aliases
    ├── data/
    │   ├── validation.py          # record validation, split integrity checks
    │   ├── merger.py              # 1:1 merge on ticket_id, text de-duplication
    │   ├── builder.py             # insight -> JSON completion column
    │   ├── splitter.py            # seeded train/val/test split
    │   ├── formatter.py           # chat-template prompt/completion + overlength filter
    │   └── pipeline.py            # DatasetBuildPipeline (local build or Hub load, publish)
    ├── models/
    │   ├── base_loader.py         # Unsloth model/tokenizer loading
    │   ├── lora_adapter.py        # LoRA attachment
    │   └── inference_loader.py    # loads the fine-tuned model for inference
    ├── training/
    │   ├── pipeline.py            # FineTuningPipeline (end-to-end orchestration)
    │   ├── trainer.py             # SFTConfig / SFTTrainer factory
    │   ├── callbacks.py           # generative JSON/schema-validity evaluation callback
    │   └── diagnostics.py         # loss-mask and EOS verification
    ├── inference/
    │   ├── engine.py              # batched greedy generation engine
    │   └── pipeline.py            # single / batch / file prediction
    ├── evaluation/
    │   ├── data_loader.py         # loads and validates the evaluation split
    │   ├── backends.py            # prediction backend protocol + local backend
    │   ├── evaluator.py           # evaluation orchestration and reporting
    │   ├── result_store.py        # crash-safe JSONL stores (results, judgments)
    │   ├── report_writer.py       # report / failed-samples / config-snapshot files
    │   ├── schemas.py             # sample, result, metric and report models
    │   ├── metrics/               # field_metrics.py · text_metrics.py · aggregator.py
    │   ├── providers/             # nim.py · scheduler.py · rate_limiter.py · retry.py · base.py
    │   └── judge/                 # runner.py · backend.py · prompts.py · schemas.py · aggregator.py
    └── services/
        ├── environment.py         # env loading, secrets, GPU / runtime report, Unsloth import guard
        ├── hub.py                 # Hub dataset load/publish, merged-model upload
        ├── io.py                  # CSV/JSON/JSONL/Parquet IO, atomic writes, DataFrame conversion
        ├── log.py                 # logging setup with structured fields
        ├── console.py             # console banners
        └── runtime.py             # GPU memory management, trainer cleanup
```

---

## Installation

**Prerequisites**

- Python 3.10 or newer.
- An NVIDIA GPU with CUDA for `train`, `infer` and `evaluate` (the code raises an error when no CUDA GPU is detected). A free Colab T4 is enough; see `notebooks/`.
- A Hugging Face token if you use private repositories or want to upload anything.
- One or more NVIDIA NIM API keys for `voc judge`.

**Steps**

```bash
git clone https://github.com/<your-username>/voc-pipeline.git
cd voc-pipeline

uv sync                # Install core dependencies
uv sync --extra train  # Install training dependencies
uv sync --extra dev    # Install development dependencies
uv sync --all-extras   # Install all extras together
cp .env.example .env   # Configure environment
uv run voc --help      # Verify installation
```

> **Note on Unsloth.** Unsloth pins its own compatible `torch` / `transformers` / `trl` versions, so they are not pinned here. Install Unsloth as described in its documentation (on Colab: `pip install unsloth`).

`voc judge` only needs the core install. `voc train`, `voc infer` and `voc evaluate` need the `train` extra and a CUDA GPU.


---

## Usage

Run all commands from the repository root: the default config paths (`configs/*.yaml`) are relative to the working directory. Every command accepts `--config PATH` and repeatable `--set KEY=VALUE` overrides (values are parsed as YAML).



### Quick start: run the published model

By default `voc infer` loads the fine-tuned Qwen3-0.6B model from the Hugging Face Hub.

```bash
voc infer --text "Subject: Double charge on my invoice. Body: I was billed twice for order A-10293. Please refund the duplicate."
```

The result is a JSON record:

| Key | Meaning |
|---|---|
| `sample_id` | short hash of the input text |
| `raw_output` | the model's raw generation |
| `insight` | the parsed insight object, or `null` if invalid |
| `is_json` / `is_schema_valid` | validity flags |
| `error` | error code such as `invalid_json: ...`, `schema_violation: ...`, `empty_input`, `prompt_too_long`, or `null` |

---

### Build the dataset locally (optional)

By default, training pulls the processed splits from the Hub (`data.load_from: hub`). To rebuild them from raw files, place these in `data/raw/`:

- `support_tickets.jsonl`: columns `ticket_id`, `text`
- `ticket_insights.jsonl`: `ticket_id` plus the nine insight fields

Then train with the local source:

```bash
voc train --set data.load_from=local
voc train --set data.load_from=local --set hub.upload_processed_dataset=true --set hub.upload_raw_dataset=true
```

The merged, validated, split data is also written to `data/processed/processed_dataset.jsonl` (columns `text`, `completion`, `split`). Use JSONL, JSON or Parquet for the insights file: CSV cannot hold the `entities` list.

---

### Train

```bash
voc train                                   # full run with configs/training.yaml
voc train --experiment                      # 2-step smoke test: no uploads, "-test" output suffix
voc train --resume                          # resume from the latest checkpoint
voc train --resume model/Qwen3-0.6B-Insight-Extractor/checkpoint-50
voc train --set lora.base_model_id=Qwen/Qwen3-1.7B --set training.learning_rate=0.0001
voc train --set hub.upload_model=true       # merge LoRA into 16-bit weights and push to the Hub
```

Output goes to `model/<Repo-Name>/`, for example `model/Qwen3-1.7B-Insight-Extractor/`. Hub uploads are **off by default**.

Base-model IDs used for the three published models: `Qwen/Qwen3-0.6B`, `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B-Instruct-2507`.

---

### Inference on files

```bash
voc infer --input emails.csv --output predictions.jsonl
voc infer --input emails.parquet --output predictions.jsonl --set text_column=body
voc infer --text "..." --set inference.model.base_model_id=Qwen/Qwen3-1.7B
voc infer --text "..." --set inference.model_path=./model/Qwen3-0.6B-Insight-Extractor
```

`--input` accepts CSV, JSON, JSONL or Parquet and requires `--output`. The text column defaults to `text`. Each output line has the same shape as the single-text record. A summary (`total`, `schema_valid`, `errors`) is printed at the end.

---

### Evaluate

```bash
voc evaluate --run-id qwen3-0.6b                   # generate on the test split, score, write the report
voc evaluate --run-id qwen3-0.6b                   # run again to resume: successes kept, failed/pending rerun
voc evaluate --run-id qwen3-0.6b --failed-only     # rerun only failed samples
voc evaluate --run-id smoke --limit 20             # quick check on the first 20 samples
voc evaluate --run-id qwen3-1.7b --set inference.model.base_model_id=Qwen/Qwen3-1.7B
```

If `--run-id` is omitted, a run id such as `eval-local-20260101-120000` is generated (UTC timestamp). Resuming is refused if the model, model source or path, `max_new_tokens`, dataset source or split, or the Hub namespace/suffix changed since the run started: use a new run id instead.

---

### Judge

```bash
voc judge --run-id qwen3-0.6b                      # score a finished evaluation run with the NIM judge
voc judge --run-id qwen3-0.6b --limit 10           # cheap smoke test
```

Only schema-valid predictions are judged. Judgments are saved per sample, so an interrupted or partially failed run can be repeated and only the missing ones are redone. Judgment files are namespaced by `judge.provider_id`; switching the judge model under the same id is refused.

---

### Run artifacts

Evaluation and judge outputs land in `results/<run-id>/`:

| File | Content |
|---|---|
| `results.jsonl` | one record per sample: prediction, reference, validity flags, attempts, latency |
| `report.json` | run status, metrics, metric definitions, provider stats, skipped / failed samples |
| `failed_samples.jsonl` | samples without a prediction |
| `config_snapshot.json` | resolved config used for the run (secrets are masked) |
| `judgments-<judge_id>.jsonl` | one judge verdict per sample |
| `judge_report-<judge_id>.json` | aggregated judge metrics |

---

### Exit codes

| Code | Meaning |
|---|---|
| `0` | success |
| `1` | error (configuration, data, environment, unexpected) |
| `2` | finished but incomplete: failed or pending samples, or schema-invalid rows |
| `130` | interrupted (Ctrl+C); partial results are saved |

---

### Logs

Rotating logs are written to `logs/voc_<YYYYMMDD>.log` (1 MB per file, 5 backups). The console shows errors only by default; for progress output use `--set logging.console_level=INFO`.

---

## Configuration


### Environment variables

Copy `.env.example` to `.env` (loaded automatically).

| Variable | Purpose |
|---|---|
| `HF_TOKEN` | Hub access: required for private repos and any upload |
| `HF_NAMESPACE` | Hub user or organisation for datasets and models (default: `AbhishekG711`) |
| `VOC_PROJECT_ROOT` | overrides `paths.project_root`, the folder holding `data/`, `model/`, `results/`, `logs/` |
| `NVIDIA_API_KEY` | first NIM API key for the judge |
| `NVIDIA_API_KEY_2`, `NVIDIA_API_KEY_3` | additional keys for the same endpoint; they must be distinct |

Precedence: `--set` overrides > YAML file. `VOC_PROJECT_ROOT` overrides the YAML project root; `HF_TOKEN` and `HF_NAMESPACE` fill in only when the YAML does not set them.

---

### Config files

| File | Used by |
|---|---|
| `configs/training.yaml` | `voc train` |
| `configs/experiment.yaml` | `voc train --experiment` |
| `configs/inference.yaml` | `voc infer` |
| `configs/evaluation.yaml` | `voc evaluate`, `voc judge` |

---

### Key training settings (`configs/training.yaml`)

| Key | Default | Notes |
|---|---|---|
| `data.load_from` | `hub` | `hub` loads processed splits; `local` builds from `data/raw/` |
| `data.train_frac` / `val_frac` / `test_frac` | `0.85` / `0.10` / `0.05` | must sum to 1 |
| `data.seed` | `3407` | split and training seed |
| `lora.base_model_id` | `Qwen/Qwen3-0.6B` | |
| `lora.max_sequence_length` | `4096` | prompt + completion token limit |
| `lora.use_4bit_quantization` | `false` | |
| `lora.enable_thinking` | `false` | Qwen3 thinking mode in the chat template |
| `lora.lora_r` | `32` | `lora_alpha = 2 x lora_r` |
| `training.global_batch_size` / `per_device_batch_size` | `32` / `2` | gradient accumulation is derived (16 steps) |
| `training.num_epochs` / `max_steps` | `1` / `-1` | `max_steps > 0` takes precedence over epochs |
| `training.learning_rate` | `0.0002` | linear schedule, 10 warmup steps, weight decay 0.01, `adamw_8bit` |
| `training.eval_steps` / `save_steps` / `save_total_limit` | `25` / `50` / `3` | `save_steps` must be a multiple of `eval_steps` |
| `training.metric_for_best_model` | `eval_loss` | also supports `eval_json_valid`, `eval_schema_valid` |
| `training.completion_only_loss` / `packing` | `true` / `false` | packing is incompatible with completion-only loss |
| `generation_eval.sample_size` / `evaluation_frequency` | `32` / `5` | generative validity check on validation samples, every 5th evaluation |
| `hub.private` | `true` | visibility of repos created by this tool |
| `hub.upload_raw_dataset` / `upload_processed_dataset` / `upload_model` | `false` | opt-in uploads (datasets are only uploaded for a local build) |
| `logging.console_level` / `file_level` | `ERROR` / `INFO` | |

`configs/experiment.yaml` applies `max_steps: 2`, `warmup_steps: 0` and step-1 logging, saving and evaluation, and forces all uploads off.

---

### Key evaluation settings (`configs/evaluation.yaml`)

| Key | Notes |
|---|---|
| `dataset.source` / `dataset.split` | where to read the evaluation split (`hub` or `local`) and which split (default `test`) |
| `inference.source` | `hub` loads the published merged model; `local` loads the output of `voc train` from `model/<Repo-Name>/` |
| `inference.model.base_model_id` | selects the model size under test |
| `inference.generation` | `max_new_tokens` (512) and `batch_size` (4) |
| `retry` | `max_attempts`, `base_delay_seconds`, `max_delay_seconds`, `max_retry_after_seconds` |
| `judge.provider_id` / `base_url` / `model` | judge identity and NIM endpoint (`nvidia/nemotron-3.5-super-vl-120b-a12b`) |
| `judge.api_key_env_var` / `extra_api_key_env_vars` | names of the environment variables holding the keys |
| `judge.requests_per_minute` | request-start limit per key |
| `judge.shared_requests_per_minute` | combined limit across all keys: set it when the keys belong to one account |
| `judge.max_concurrent_requests` | concurrent requests per key |
| `judge.request_params` | passed to the API, for example `temperature: 0.0`, `max_tokens: 8192` |
| `judge.timeouts` / `judge.retry` | optional per-judge HTTP timeouts and retry policy (falls back to the top-level `retry`) |
| `progress_log_interval` | log a progress line every N finished samples |

---

## Results

Evaluated on the held-out test split: 276 emails never used for training or checkpoint selection.

### Deterministic metrics

| Metric | What it measures | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B-Instruct-2507 |
|---|---|---|---|---|
| `total_samples` | test samples evaluated | 276 | 276 | 276 |
| `coverage` | completed / total; failed or pending samples count against it | 100.0% | 100.0% | 100.0% |
| `json_valid_rate` | completed predictions that parse as strict JSON | 100.0% | 100.0% | 100.0% |
| `schema_valid_rate` | completed predictions that validate against the schema | 100.0% | 99.6% | 99.6% |
| `core_exact_match` | all five core fields correct, over schema-valid predictions | 60.5% | 59.3% | 61.5% |
| `end_to_end_core_exact_match` | same, over **all** samples; invalid, failed and pending count as wrong | 60.5% | 59.1% | 61.2% |
| `field_accuracy.is_actionable` | exact match | 99.3% | 99.6% | 99.3% |
| `field_accuracy.sentiment` | exact match | 80.1% | 78.9% | 81.5% |
| `field_accuracy.category` | exact match | 92.0% | 92.7% | 90.9% |
| `field_accuracy.intent` | exact match | 95.7% | 94.2% | 94.9% |
| `field_accuracy.urgency` | exact match | 86.2% | 86.9% | 87.6% |
| `urgency_within_one` | share of predictions with urgency error of at most 1 | 100.0% | 100.0% | 100.0% |
| `urgency_mae` | mean absolute urgency error (levels) | 0.14 | 0.13 | 0.12 |
| `aspect_exact_match` | case- and whitespace-insensitive equality (null equals null) | 58.7% | 58.5% | 61.8% |
| `reported_cause_presence_match` | both null or both non-null; wording is not compared | 96.4% | 96.4% | 96.4% |
| `entities_precision` | micro-averaged over exact, case-sensitive strings | 97.6% | 93.7% | 92.2% |
| `entities_recall` | micro-averaged over exact, case-sensitive strings | 93.8% | 93.0% | 93.7% |
| `entities_f1` | micro-averaged over exact, case-sensitive strings | 95.6% | 93.3% | 93.0% |
| `summary_token_f1` | bag-of-words F1 against the reference summary (a lexical proxy, not a quality judgement) | 70.0% | 71.1% | 72.0% |

The five core fields are `is_actionable`, `sentiment`, `category`, `intent` and `urgency`. For the 1.7B and 4B models, one prediction each failed schema validation, so field-level metrics cover 275 samples.

---

### Generation time

Wall-clock time to generate predictions for all 276 test emails:

| Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B-Instruct-2507 |
|---|---|---|
| 2.4 min | 4.3 min | 10.3 min |

---

### LLM-judge metrics

Judge: `nvidia/nemotron-3.5-super-vl-120b-a12b` via NVIDIA NIM, a different model from the teacher. Only schema-valid predictions are judged, so read these together with `schema_valid_rate`.

| Metric | What it measures | Qwen3-0.6B | Qwen3-1.7B | Qwen3-4B-Instruct-2507 |
|---|---|---|---|---|
| `eligible_samples` | schema-valid predictions sent to the judge | 276 | 276 | 276 |
| `judged` | samples with a valid verdict | 276 | 276 | 276 |
| `summary_faithfulness_mean` | mean 1-5: are all summary claims supported by the email? | 4.92 | 4.94 | 4.95 |
| `summary_completeness_mean` | mean 1-5: what happened, what the customer wants, secondary issues | 4.84 | 4.84 | 4.88 |
| `aspect_equivalent_rate` | judged to name the same product/feature as the reference (semantic) | 75.2% | 75.6% | 77.1% |
| `cause_grounded_rate` | among non-null `reported_cause`: the email explicitly states it | 98.5% | 99.2% | 100.0% |
| `classification_acceptable_rate` | all five core fields are defensible readings of the email | 93.1% | 95.3% | 94.9% |
| `core_mismatch_judged` | core mismatches that received a verdict | 108 | 112 | 106 |
| `core_mismatch_acceptable_rate` | among core mismatches: still accepted by the judge | 82.4% | 88.4% | 86.8% |

---

### Reading the results

- **Output is reliable at every size.** All predictions are valid JSON, and only one prediction each from the 1.7B and 4B models broke the schema. No sample failed or needed a retry.
- **Most closed fields are strong; sentiment is the weakest.** `is_actionable` 99.3-99.6%, `intent` 94.2-95.7%, `category` 90.9-92.7%, `urgency` 86.2-87.6%, `sentiment` 78.9-81.5%. `Urgency` is never more than one level from the reference.
- **The roughly 60% exact match is mostly compounding.** Multiplying the five per-field accuracies gives 60.3%, 59.7% and 61.1%, close to the measured 60.5%, 59.3% and 61.5%. That headline scores five decisions at once against one teacher's answer; the judge found 93.1-95.3% of the classifications defensible and accepted 82.4-88.4% of the mismatches.
- **Same meaning, different words.** The aspect matches the reference string 58.5-61.8% of the time, but the judge rated 75.2-77.1% as naming the same product or feature. Summaries overlap the reference's wording by 70.0-72.0% (`summary_token_f1`) yet score 4.92-4.95 out of 5 for faithfulness.
- **Model size.** On exact match the three models cannot be separated: with 276 samples the 95% confidence interval around a ~60% rate is about ±6 points. Judged quality edges up with size (summary faithfulness 4.92 to 4.95), while generation time grows about 4x from 0.6B to 4B.
- **Caveats.** Reference labels come from one LLM teacher, the judge is also an LLM rather than a human reviewer, and the test set is small.

---

## Architecture / Design

```mermaid
flowchart LR
    A["Raw tickets (JSONL)"] --> V["Validate, merge 1:1, de-duplicate"]
    B["Teacher insights (JSONL)"] --> V
    V --> S["Seeded split 85/10/5"]
    S -.->|optional upload| H[("Hub: processed dataset")]
    S --> F["Chat template + overlength filter"]
    H -.->|data.load_from=hub| F
    F --> T["LoRA SFT (Unsloth + TRL)"]
    T --> M["model/ output"]
    T -.->|optional merged upload| HM[("Hub: merged model")]
    M --> E["voc evaluate"]
    HM -.-> E
    H -.-> E
    E --> R["results/RUN_ID/report.json"]
    E --> J["voc judge (NIM)"]
    J --> JR["judge_report-JUDGE_ID.json"]
```

---

### Layers

| Layer | Package | Responsibility |
|---|---|---|
| CLI | `src/cli` | argument parsing, command dispatch, exit codes, top-level error handling |
| Config | `src/config` | Pydantic models for every setting; YAML + environment + `--set` merging |
| Core | `src/core` | the insight schema, prompt builder, constants, exception hierarchy |
| Data | `src/data` | validation, merge, de-duplication, completion building, split, chat-template formatting |
| Models | `src/models` | Unsloth model loading and LoRA attachment |
| Training | `src/training` | trainer factory, generative-validity callback, loss-mask diagnostics, orchestration |
| Inference | `src/inference` | batched greedy generation engine, single / batch / file prediction |
| Evaluation | `src/evaluation` | evaluation orchestration, metrics, crash-safe stores, reports |
| Judge and providers | `src/evaluation/judge`, `src/evaluation/providers` | NIM client, rate limiting, retries, scheduling across API keys, verdict aggregation |
| Services | `src/services` | file IO with atomic writes, Hub access, logging, GPU / runtime utilities |

---

### Key flows

**Data.** Raw tickets and teacher insights are validated record by record. Invalid rows are tolerated up to 2 %; beyond that the build stops instead of training on a biased subset. After a strict 1:1 merge on `ticket_id` and de-duplication by text, each insight is serialised to compact JSON (`GeneratedInsight.model_dump_json()`) and becomes the training completion. The data is shuffled and split with a fixed seed.

**Training.** The email is rendered through the model's chat template (`ChatPromptBuilder`), the JSON is the completion, and TRL trains with completion-only loss. Samples longer than `max_sequence_length` are dropped (and the run aborts if more than 5 % of a split would go). The best checkpoint is picked by `eval_loss`; a callback additionally measures JSON and schema validity on validation generations. The result is saved to `model/` and, if enabled, merged to 16-bit and pushed to the Hub.

**Inference.** `LocalGenerationEngine` tokenises prompts, sorts them longest-first, left-pads each batch, decodes greedily, and reports `stop` versus `length` finish reasons. Outputs are parsed by the same `parse_generated_insight` used by training callbacks, evaluation and the judge.

**Evaluation.** Samples get stable IDs derived from a hash of the email text. Each finished sample is appended to `results.jsonl` and fsynced immediately; at the end the file is compacted atomically and `report.json` is written. A config snapshot guards resumes against silent configuration drift.

**Judge.** Each schema-valid prediction is sent to the judge together with the email (the source of truth) and the reference (usually right, but possibly wrong). The judge returns a JSON verdict that is validated, with any `<think>` block stripped. A provider scheduler runs a worker pool per API key over a shared queue.

---

## Challenges & Decisions

- **Truncated JSON would poison the training targets.** Rather than truncating long samples, the formatter drops them and aborts when more than 5 % of a split is lost, because silently training on the survivors would bias the model against long emails.
- **Make sure the model learns the answer, not the prompt.** Completion-only loss is used together with a diagnostic that inspects a tokenised sample: it flags an empty mask, a mask covering the whole sequence, a trained span that does not start with `{`, and a missing EOS token.
- **One prompt path everywhere.** `ChatPromptBuilder` renders prompts for training, inference and evaluation, so there is no train/serve skew. The system prompt in `src/core/prompts.py` must stay byte-identical to the one the models were trained with (it is exempt from the line-length lint rule for that reason). Qwen3 thinking mode is disabled in the template for deterministic JSON output.
- **Data quality gates over silent cleaning.** Invalid rows, unmatched keys, duplicate keys and over-length samples all have explicit budgets or hard failures. The schema carries its own annotation rubric (tie-breakers for category, an urgency scale, rules such as "never infer a cause") so teacher labels and student outputs share one definition.
- **No train/test leakage.** Exact duplicate texts are removed before splitting, the processed local file stores the split label, and evaluation refuses to re-split local data.
- **Fit on a T4.** Gradient accumulation reaches the global batch size with a per-device batch of 2, 8-bit AdamW and Unsloth gradient checkpointing keep memory low, precision falls back to fp16 when bf16 is unsupported, inference batches are length-sorted, and OOM errors point to the relevant knobs.
- **Best checkpoint selection without wasted work.** `eval_loss` is the default selection metric. A failing generative check never aborts training, but a failure to switch the model back to training mode does, because continuing would corrupt the run.
- **Honest evaluation numbers.** `end_to_end_core_exact_match` keeps failed, invalid and pending samples in the denominator, and `coverage` reports how many samples produced a prediction at all.
- **Teacher labels are not ground truth.** The judge sees the email as the single source of truth and treats the reference as fallible, and it is a different model (Nemotron) from the teacher (DeepSeek-V4-Pro), so the teacher does not grade its own labels. `core_mismatch_acceptable_rate` quantifies how many "errors" are really label noise, and `summary_token_f1` is documented as a lexical proxy only.
- **Judge hardening.** Email, reference and prediction are passed inside tags the judge is told to treat as data, not instructions. Verdicts are validated against a schema, failures are stored with a reason, and a rerun redoes only the unfinished samples.
- **Rate limits and fault tolerance for the judge.** Every key has its own request-start limiter chained to an optional shared limiter (for keys on one account). `429` responses pause all keys, `Retry-After` is honoured up to a cap, retries use jittered exponential backoff, a retried item prefers a different key, and `401`/`403`/`404` disable the offending key for the run. Duplicate keys are rejected because they would be counted as separate quotas.
- **Crash safety.** Result and judgment files are appended with fsync per sample and rewritten atomically (temp file, fsync, rename), so an interrupt never leaves a half-written file.
- **Safe defaults for publishing.** Hub uploads are off by default, repositories are created private, experiment mode forces uploads off, and uploads detect Hub repo renames.
- **Lazy heavy imports.** Unsloth must be imported before Transformers/TRL, and `voc judge` should work without a GPU stack, so those imports happen only inside the commands that need them.

---

## Future Improvements

- **Constrained decoding** (JSON-schema or grammar-guided) to push JSON and schema validity towards 100 %, especially for the smallest model.
- **Hosted-model evaluation.** `PredictionBackend` and the provider scheduler are already pluggable; wiring a NIM or other API backend into `voc evaluate` would allow side-by-side comparison with the fine-tuned models.
- **Human-verified gold subset** of the test split. The judge accepts 82-88% of core mismatches, so it is unclear how much of the gap to 100% is label noise and how much is judge leniency.
- **Base-model baseline and confidence intervals.** Evaluate the untuned Qwen3 models with the same pipeline and report bootstrap confidence intervals in `report.json`.
- **Multilingual data**, since the current pipeline targets English.
- **Per-request latency and throughput benchmarks** for each model size.
- **Console progress reporting** for long evaluation and judge runs (currently in the log file unless the console level is lowered).
- **CI and packaging:** a GitHub Actions workflow running `ruff`, `mypy` and `pytest`, a Docker image, and shipping default configs with the package so `voc` runs from any directory.

---

## License

Released under the [Apache License 2.0](LICENSE).

Base models, the source dataset and the teacher/judge models are subject to their own licenses and terms of use.

---

## Acknowledgements

- [Unsloth](https://github.com/unslothai/unsloth) and [TRL](https://github.com/huggingface/trl) for efficient fine-tuning.
- The Qwen team for the Qwen3 base models.
- [Prady06/customer-support-tickets](https://huggingface.co/datasets/Prady06/customer-support-tickets) for the source emails.
- NVIDIA NIM for hosting the teacher (DeepSeek-V4-Pro) and judge (Nemotron) models.
