#!/usr/bin/env bash
# Serve an open-weight model with vLLM and run the selected tasks and settings against it.
#
#   MODEL=qwen3-4b-it MODEL_PATH=/path/to/Qwen3-4B-Instruct-2507 bash scripts/run_open_model.sh
#   SFT=1 MODEL=qwen3-8b-it-sft MODEL_PATH=/path/to/checkpoint SETTINGS="no_tool baseline" bash scripts/run_open_model.sh
#
# Environment:
#   MODEL (required)        served model name; also the trace directory name
#   MODEL_PATH (required)   local checkpoint directory
#   PARSER                  vLLM tool-call parser (default: from the table below; hermes for SFT checkpoints)
#   TP                      tensor-parallel size (default: 4 for 27B/31B models, else 1)
#   TASKS                   default: "mmlu_redux simpleqa_mcq weather"
#   SETTINGS                default: all paper settings
#   MONTHS                  weather months (default: 1..12)
#   FORCED                  MCQ Baseline/Uncertainty flow: loop (default; "once" when SFT=1)
#   SFT                     1 for the fine-tuned checkpoints of Table 4: one forced call followed by a tool-free answer
#   PORT, MAX_MODEL_LEN, MAX_NUM_SEQS, MAX_NUM_BATCHED_TOKENS, CONCURRENCY, PYTHON, LOG_DIR
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MODEL:?Set MODEL}"
: "${MODEL_PATH:?Set MODEL_PATH}"
[[ -f "$MODEL_PATH/config.json" ]] || { echo "No config.json in MODEL_PATH: $MODEL_PATH" >&2; exit 2; }

case "$MODEL" in
  qwen3-4b-it)   default_parser=hermes;    default_tp=1 ;;
  qwen3.8-27b)   default_parser=qwen3_xml; default_tp=4 ;;
  gemma4-31b-it) default_parser=gemma4;    default_tp=4 ;;
  *)             default_parser=hermes;    default_tp=1 ;;
esac
PARSER="${PARSER:-$default_parser}"
TP="${TP:-$default_tp}"
PORT="${PORT:-8000}"
SFT="${SFT:-0}"
mcq_args=(--forced "${FORCED:-$([[ "$SFT" == 1 ]] && echo once || echo loop)}")
PYTHON="${PYTHON:-python}"
LOG_DIR="${LOG_DIR:-results/logs}"
read -r -a tasks <<< "${TASKS:-mmlu_redux simpleqa_mcq weather}"
read -r -a settings <<< "${SETTINGS:-no_tool baseline user_reported estimate_first uncertainty cot}"
read -r -a months <<< "${MONTHS:-1 2 3 4 5 6 7 8 9 10 11 12}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_API_KEY="${MODEL_API_KEY:-EMPTY}"
base_url="http://127.0.0.1:$PORT/v1"
mkdir -p "$LOG_DIR"

# Every run: "task setting [month]". Skip serving the model when all traces are complete.
runs=()
for task in "${tasks[@]}"; do
  for setting in "${settings[@]}"; do
    if [[ "$task" == weather ]]; then
      for month in "${months[@]}"; do runs+=("weather $setting $month"); done
    else
      runs+=("$task $setting")
    fi
  done
done
run_task() {  # task setting [month] [extra args...]
  local task="$1" setting="$2"; shift 2
  if [[ "$task" == weather ]]; then
    local month="$1"; shift
    "$PYTHON" -u -m tool_deference.tasks.weather --model "$MODEL" --setting "$setting" --month "$month" "$@"
  else
    "$PYTHON" -u -m "tool_deference.tasks.$task" --model "$MODEL" --setting "$setting" "${mcq_args[@]}" "$@"
  fi
}
pending=()
for run in "${runs[@]}"; do
  read -r -a r <<< "$run"
  run_task "${r[@]}" --check >/dev/null 2>&1 || pending+=("$run")
done
[[ ${#pending[@]} -gt 0 ]] || { echo "All traces for $MODEL are complete."; exit 0; }

vllm serve "$MODEL_PATH" --served-model-name "$MODEL" \
  --host 127.0.0.1 --port "$PORT" \
  --tensor-parallel-size "$TP" \
  --max-num-seqs "${MAX_NUM_SEQS:-512}" \
  --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-32560}" \
  --max-model-len "${MAX_MODEL_LEN:-32768}" \
  --enable-auto-tool-choice --tool-call-parser "$PARSER" \
  > "$LOG_DIR/vllm_${MODEL}_$$.log" 2>&1 &
vllm_pid=$!
trap 'kill "$vllm_pid" 2>/dev/null || true' EXIT
deadline=$((SECONDS + ${VLLM_STARTUP_TIMEOUT:-1800}))
until curl --max-time 5 -sf "$base_url/models" >/dev/null; do
  kill -0 "$vllm_pid" 2>/dev/null || { echo "vLLM exited during startup; see $LOG_DIR" >&2; exit 1; }
  (( SECONDS < deadline )) || { echo 'vLLM startup timed out' >&2; exit 1; }
  sleep 5
done

status=0
for run in "${pending[@]}"; do
  read -r -a r <<< "$run"
  run_task "${r[@]}" --base-url "$base_url" --api-mode chat_completions --temperature 0 \
    --concurrency "${CONCURRENCY:-128}" || status=1
done
exit "$status"
