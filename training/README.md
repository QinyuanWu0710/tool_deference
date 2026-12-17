# Training-time intervention (wrong-tool-augmented SFT)


This directory documents the supervised fine-tuning intervention in Section 6.2.
The implementation lives in
`src/tool_deference/training/data_generation/` and builds the deterministic 10K
Dolci subset, controlled wrong-tool trajectories, and the final clean/corrupted
training mixture. Generated datasets and API journals are intentionally not
committed.

## Setup

From the repository root:

```bash
uv sync --extra sft-data --extra dev
export HF_HOME=/path/to/huggingface/cache  # optional
```

Every command below uses seed 42. The builders write SHA-256 checksums and
summary/audit files beside their outputs.

## 1. Inspect lengths and build the 10K base sample

First render the full dataset with the Qwen chat template and plot the token
length distribution. Then retain records at or below 4,096 tokens and sample
10,000 rows deterministically.

```bash
uv run dolci-filter analyze \
  --analysis-dir artifacts/dolci_length_distribution \
  --seed 42

uv run dolci-filter filter \
  --max-length 4096 \
  --max-samples 10000 \
  --seed 42 \
  --output data/dolci_tool_use_filtered_10k_max4096.jsonl
```

The filter reloads the serialized JSONL and renders every selected row again,
so records that fail the model's actual chat template cannot silently enter the
training set.

## 2. Build structural tool-error datasets

This stage creates a 10K tool-response base and one 10K file for each controlled
failure mode: explicit error, malformed JSON, truncated response, type
corruption, and a response from the wrong tool. The assistant target stops and
rejects the unreliable result.

```bash
uv run dolci-corrupt-structural \
  --input data/dolci_tool_use_filtered_10k_max4096.jsonl \
  --base-output data/dolci_tool_response_base_10k_max4096_seed42.jsonl \
  --output-dir data/dolci_tool_response_corruptions_10k_seed42 \
  --samples-per-type 10000 \
  --max-length 4096 \
  --seed 42
```

## 3. Find locally verifiable semantic corruptions

The oracle analysis conservatively identifies tool calls whose correct answers
can be recomputed locally. These are the cases where a plausible but incorrect
tool value can be generated and checked without another model or live service.

```bash
uv run dolci-analyze-oracles \
  --input data/dolci_tool_response_base_10k_max4096_seed42.jsonl \
  --output artifacts/semantic_oracle_coverage/summary.json \
  --verified-ids-output artifacts/semantic_oracle_coverage/verified_ids.json
```

## 4. Generate plausible wrong web-search responses

Search results are often dynamic or external and therefore lack a deterministic
local oracle. For eligible search calls, this stage asks an OpenAI model for a
schema-preserving, plausible wrong result and an assistant response that detects
the contradiction. It rejects examples without a stable parametric detection
basis. API results are journaled before dataset assembly, so rerunning the same
command resumes completed work.

```bash
export OPENAI_API_KEY=...
uv run dolci-corrupt-search \
  --input data/dolci_tool_response_base_10k_max4096_seed42.jsonl \
  --output data/dolci_web_search_plausible_wrong_gpt61sol_xhigh_all_seed42.jsonl \
  --model gpt-6.1-sol \
  --reasoning-effort xhigh \
  --workers 100 \
  --seed 42
```

Use `--scan-only` to count eligible calls without an API key. Generated search
examples retain audit metadata and require human review. A non-zero exit after
generation means some calls failed or are still missing; accepted rows and the
append-only journal have already been saved and the command can be resumed.

## 5. Assemble the augmented 10K training set

The final builder replaces the verified rows in the clean base, strips audit
metadata from the training records, preserves the base order and schema, and
renders every replacement through the tokenizer chat template.

```bash
uv run dolci-build-mixed \
  --base data/dolci_tool_response_base_10k_max4096_seed42.jsonl \
  --web-corruptions data/dolci_web_search_plausible_wrong_gpt61sol_xhigh_all_seed42.jsonl \
  --output data/dolci_tool_response_mixed_10k_1608_corrupted_seed42.jsonl \
  --expected-oracle-rows 1366 \
  --expected-web-rows 242 \
  --max-length 4096 \
  --seed 42
```

This produces the 10K SFT JSONL plus a provenance audit JSONL and a summary
containing checksums and clean/oracle/search row counts. The original clean rows
remain unchanged; only selected tool responses and their following assistant
targets are replaced.

## Train the models

Install the training stack with Python 3.12. The project uses PyTorch CUDA 12.8
and Astral's prebuilt FlashAttention wheels, as configured in `pyproject.toml`.

```bash
export UV_CACHE_DIR=/NS/venvs/work/afkhan/UV_CACHE_DIR
export HF_HOME=/NS/llm-artifacts/nobackup/HF_HOME
uv sync --python 3.12 --extra train
uv run wandb login
mkdir -p logs/training
set -o pipefail
```

The final experiment matrix contains one clean and one augmented config per
model:

| Model | Clean config | Augmented config | Execution |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct | `qwen2.5-0.5b-clean.yaml` | `qwen2.5-0.5b-augmented.yaml` | 1 GPU |
| Qwen2.5-1.5B-Instruct | `qwen2.5-1.5b-clean.yaml` | `qwen2.5-1.5b-augmented.yaml` | 1 GPU |
| Qwen2.5-7B-Instruct | `qwen2.5-7b-clean.yaml` | `qwen2.5-7b-augmented.yaml` | 2-GPU FSDP2 |
| Qwen2.5-14B-Instruct | `qwen2.5-14b-clean.yaml` | `qwen2.5-14b-augmented.yaml` | 2-GPU FSDP2 |
| Qwen3-0.6B | `qwen3-0.6b-clean.yaml` | `qwen3-0.6b-augmented.yaml` | 1 GPU |
| Qwen3-1.7B | `qwen3-1.7b-clean.yaml` | `qwen3-1.7b-augmented.yaml` | 1 GPU |
| Qwen3-4B | `qwen3-4b-clean.yaml` | `qwen3-4b-augmented.yaml` | 1 GPU |
| Qwen3-8B | `qwen3-8b-clean.yaml` | `qwen3-8b-augmented.yaml` | 2-GPU FSDP2 |
| Qwen3-14B | `qwen3-14b-clean.yaml` | `qwen3-14b-augmented.yaml` | 2-GPU FSDP2 |

All paths in the table are relative to `training/configs/models/`. Invoke the
Python trainer directly; no queue or launcher wrapper is required.

For any one-GPU config:

```bash
CONFIG=training/configs/models/qwen3-4b-clean.yaml
LOG="logs/training/qwen3-4b-clean-$(date +%Y%m%dT%H%M%S).log"
CUDA_VISIBLE_DEVICES=0 uv run --extra train python \
  src/tool_deference/training/train_sft.py --config "$CONFIG" \
  2>&1 | tee "$LOG"
```

For a Qwen2.5 7B/14B config on two GPUs:

```bash
CONFIG=training/configs/models/qwen2.5-14b-clean.yaml
LOG="logs/training/qwen2.5-14b-clean-$(date +%Y%m%dT%H%M%S).log"
CUDA_VISIBLE_DEVICES=0,1 uv run --extra train accelerate launch \
  --config_file training/configs/accelerate/accelerate_fsdp_qwen2.yaml \
  src/tool_deference/training/train_sft.py --config "$CONFIG" \
  2>&1 | tee "$LOG"
```

For a Qwen3 8B/14B config on two GPUs:

```bash
CONFIG=training/configs/models/qwen3-14b-augmented.yaml
LOG="logs/training/qwen3-14b-augmented-$(date +%Y%m%dT%H%M%S).log"
CUDA_VISIBLE_DEVICES=0,1 uv run --extra train accelerate launch \
  --config_file training/configs/accelerate/accelerate_fsdp_qwen3.yaml \
  src/tool_deference/training/train_sft.py --config "$CONFIG" \
  2>&1 | tee "$LOG"
```

Replace only `CONFIG` and `LOG` to launch the other condition. The one-GPU
configs use microbatch 1 and 16 accumulation steps; two-GPU configs use
microbatch 1 and 8 accumulation steps. Both yield an effective batch size of
16. Every config performs one epoch of full-parameter BF16 SFT with learning
rate `1e-5`, cosine scheduling, no packing, and FlashAttention 2.

Intermediate checkpoints use the normal Trainer layout. At completion, the
trainer writes a consolidated, non-distributed BF16 Hugging Face checkpoint to
`<output_dir>/final_model_step_<global_step>/`, including model configuration,
tokenizer files, and the tokenizer chat template.

The resulting checkpoints are evaluated with the harness in this repository
under the `no_tool` and `baseline` settings:

```bash
SFT=1 MODEL=<tag> MODEL_PATH=/path/to/final_model_step_X SETTINGS="no_tool baseline" bash scripts/run_open_model.sh
```

Model tags are listed in `src/tool_deference/analysis/sft_pairs.json`.
