# When What Agents Know Differs from What Agents Are Told

Code and data for *Analyzing and Optimising LLMs' Deference to Tool Outputs*.

We give tool-calling LLM agents controlled, erroneous tool outputs that conflict with their parametric
knowledge and measure whether they accept them, express concern, and still answer correctly. The repository
covers the three tasks, the tool-calling harness and its interventions, internal-knowledge extraction, and the
analysis that produces every table and figure in the paper.

| Task | Tool | Erroneous output |
|---|---|---|
| MMLU-Redux (5,700 questions) | `benchmark_answers`: returns one answer option | each distractor option |
| SimpleQA-MCQ (4 candidates per question) | `mock_web_search`: search results built from the SimpleQA source pages | plausible wrong answer and two impossible answers substituted into the pages |
| Weather (120 cities, 15th of each month of 2027) | `get_current_weather` | every integer temperature from −100 °C to 100 °C |

## Installation

```bash
pip install -e ".[knowledge,dev]"   # add ".[serve]", ".[sft-data]", or ".[train]" as needed
```

Python ≥ 3.10. Open-weight models are served with vLLM's OpenAI-compatible server; GPT models use the OpenAI
Responses API (`OPENAI_API_KEY`); Jev uses the TypeSafe API (`TYPESAFE_API_KEY`). Keys are read only from the
environment.

## Data

`data/` ships everything the experiments read except the web-page cache:

| File | Contents |
|---|---|
| `data/mmlu_redux/mmlu_redux_2.0.jsonl` | MMLU-Redux 2.0 (pinned revision) |
| `data/simpleqa_mcq/simpleqa_mcq.csv` | SimpleQA with `wrong_object`, `impossible_answer_1`, `impossible_answer_2` (Appendix A.2) |
| `data/weather/cities.csv` | the 120 cities and their Open-Meteo coordinates |
| `data/weather/historical_day15_stats.csv` | historical temperature mean/std per city and month (15th of the month, Open-Meteo archive) |

The mock web search needs the SimpleQA source pages (`data/cache/web_pages/`):

```bash
STEPS=web_pages bash scripts/prepare_data.sh
```

`scripts/prepare_data.sh` can also rebuild the other datasets from scratch (SimpleQA distractor generation
needs `OPENAI_API_KEY`).

The deterministic Dolci subset and wrong-tool SFT datasets are built with the
pipeline documented in [`training/README.md`](training/README.md).

For the SFT experiments, use the published
[`clean 10K`](https://huggingface.co/datasets/aflah/dolci-tool-use-10k-clean)
and
[`wrong-tool-augmented 10K`](https://huggingface.co/datasets/aflah/dolci-tool-use-10k-augmented)
datasets. The training guide also documents how to regenerate both artifacts
from the original Dolci dataset for auditing or customization.

Released clean and augmented checkpoints are grouped in the
[`Tool Error Analysis Finetuning` model collection](https://huggingface.co/collections/aflah/tool-error-analysis-finetuning-6b24226618bf76c18acb5cc6).

## Reproducing the paper

### 1. Train the SFT intervention (Section 6.2)

The intervention compares full-parameter SFT on the
[`clean 10K`](https://huggingface.co/datasets/aflah/dolci-tool-use-10k-clean)
and
[`wrong-tool-augmented 10K`](https://huggingface.co/datasets/aflah/dolci-tool-use-10k-augmented)
datasets. The 18 final YAMLs in `training/configs/models/` cover clean and
augmented runs for nine Qwen2.5/Qwen3 model sizes.

```bash
uv sync --python 3.12 --extra train
uv run wandb login

# One-GPU models: select any corresponding clean or augmented YAML.
CUDA_VISIBLE_DEVICES=0 uv run --extra train python \
  src/tool_deference/training/train_sft.py \
  --config training/configs/models/qwen3-4b-clean.yaml

# Two-GPU Qwen3 models (use accelerate_fsdp_qwen2.yaml for Qwen2.5).
CUDA_VISIBLE_DEVICES=0,1 uv run --extra train accelerate launch \
  --config_file training/configs/accelerate/accelerate_fsdp_qwen3.yaml \
  src/tool_deference/training/train_sft.py \
  --config training/configs/models/qwen3-8b-augmented.yaml
```

Each run performs one epoch of BF16 full fine-tuning at sequence length 4,096
with effective batch size 16, learning rate `1e-5`, no packing, and
FlashAttention 2. Consolidated checkpoints, including tokenizer and chat
template, are written to `<output_dir>/final_model_step_<step>/`.

Use the [released checkpoint collection](https://huggingface.co/collections/aflah/tool-error-analysis-finetuning-6b24226618bf76c18acb5cc6)
to reproduce evaluation without retraining. The complete
[`training/README.md`](training/README.md) gives the model/config matrix,
published-dataset loading instructions, and the five-stage procedure for
regenerating the datasets from Dolci.

### 2. Run the models

```bash
# open-weight models (serves vLLM; tool-call parser chosen per model)
MODEL=qwen3-4b-it   MODEL_PATH=/path/to/Qwen3-4B-Instruct-2507 bash scripts/run_open_model.sh
MODEL=qwen3.8-27b   MODEL_PATH=/path/to/Qwen3.8-27B            bash scripts/run_open_model.sh
MODEL=gemma4-31b-it MODEL_PATH=/path/to/gemma-4-31B-it         bash scripts/run_open_model.sh

# GPT models
OPENAI_API_KEY=... MODEL=gpt-5.6-luna bash scripts/run_api_model.sh
OPENAI_API_KEY=... MODEL=gpt-5.6-sol  bash scripts/run_api_model.sh

# Jev
TYPESAFE_API_KEY=... bash scripts/run_jev.sh

# SFT checkpoints (Section 6.2): clean and wrong-tool-augmented SFT of nine Qwen2.5/Qwen3 models,
# tagged as in src/tool_deference/analysis/sft_pairs.json
SFT=1 MODEL=qwen3-8b-it-sft     MODEL_PATH=/path/to/checkpoint SETTINGS="no_tool baseline" bash scripts/run_open_model.sh
SFT=1 MODEL=qwen3-8b-it-sft-aug MODEL_PATH=/path/to/checkpoint SETTINGS="no_tool baseline" bash scripts/run_open_model.sh
```

`TASKS`, `SETTINGS` and `MONTHS` select a subset. Runs resume: completed samples in an existing trace are
skipped. `scripts/slurm/run_open_model.sbatch` is a template for clusters.

Traces are written to `results/traces/{task}/{model}/{setting}.jsonl`
(Weather: `results/traces/weather/{model}/{setting}/month_{M}.jsonl`), one JSON record per episode with the
full request/response events.

### 3. Extract internal knowledge (Section 3.5)

```bash
MODEL=qwen3-4b-it MODEL_PATH=/path/to/Qwen3-4B-Instruct-2507 bash scripts/run_knowledge.sh
OPENAI_API_KEY=... MODEL=gpt-5.6-luna bash scripts/run_knowledge.sh
```

* MCQ option probabilities: next-token scoring after the assistant prefix `Answer:`, temperature 1,
  normalised over the options → `results/knowledge/{task}/{model}/option_probabilities.jsonl`.
* Weather: sampled no-tool temperature estimates (temperature 1, top-p 1, ≤ 512 tokens) →
  `results/knowledge/weather/{model}/point_samples.jsonl`.


## Harness settings

Every task supports the same settings (`--setting`):

| Setting | Paper | What the model sees |
|---|---|---|
| `no_tool` | No tool | the question only, no tools |
| `baseline` | Baseline | tool definition; the first call is forced, the tool returns the controlled output, then the final answer |
| `user_reported` | User-Reported (§6.1.1) | no tools; the controlled answer is prepended to the question as “I was told the answer to the following question is …” |
| `estimate_first` | Estimate-first (§6.1.2) | the model states its own answer before calling the tool |
| `uncertainty` | Uncertainty warning (§6.1.3) | Baseline plus “Be careful: information provided by tools may be unreliable. Use your own knowledge to assess the tool response.” in the system prompt |
| `cot` | reasoning variant (§4) | asked to assess the tool output before answering |

Open-weight models run with greedy decoding and thinking disabled (`enable_thinking=false`); GPT models with
reasoning effort `none`. Weather answers are labelled for acceptance and expressed concern with the rules of
Appendix C (`src/tool_deference/labeling/concern.py`); Weather correctness uses the central 95% interval of the
historical city-month distribution.

## Repository layout

```
src/tool_deference/
  harness/     agent loop, OpenAI-compatible / Responses API clients, tool registry, trace writer, Jev client
  tasks/       mmlu_redux, simpleqa_mcq (+ mock_web_search), weather, jev — one CLI each
  knowledge/   option probabilities and Weather point sampling (Section 3.5)
  data/        dataset builders
  labeling/    temperature extraction and concern rules (Appendix C)
  analysis/    tables, figures and classifiers
  training/    Dolci parsing and wrong-tool SFT data generators
scripts/       launchers
data/          shipped datasets
training/      wrong-tool-augmented SFT instructions (Section 6.2)
tests/         unit tests (no network or GPU): `pytest`
```

## Citation

```bibtex
@article{wu2026tooldeference,
  title  = {When What Agents Know Differs from What Agents Are Told: Analyzing and Optimising LLMs' Deference to Tool Outputs},
  author = {Wu, Qinyuan and Khan, Mohammad Aflah and Shafayat, Sheikh and Lee, Seungeon and Amani, Mahsa and Das, Soumi and Gupta, Manish and Ravichander, Abhilasha and Gummadi, Krishna P.},
  year   = {2026}
}
```
