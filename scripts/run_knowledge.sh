#!/usr/bin/env bash
# Internal-knowledge extraction (Section 3.5): MCQ option probabilities and no-tool Weather samples.
#
#   MODEL=qwen3-4b-it MODEL_PATH=/path/to/Qwen3-4B-Instruct-2507 bash scripts/run_knowledge.sh   # serves vLLM
#   MODEL=qwen3-4b-it MODEL_PATH=/path/to/... BASE_URL=http://host:8000/v1 bash scripts/run_knowledge.sh  # existing server
#   MODEL=gpt-5.6-luna OPENAI_API_KEY=... bash scripts/run_knowledge.sh                           # Weather samples only
#
# Open models: option probabilities for mmlu_redux and simpleqa_mcq (needs the tokenizer in MODEL_PATH and a vLLM
# server supporting `logprob_token_ids`) and Weather point samples via the completions endpoint.
# GPT models: Weather point samples via the Responses API (token log probabilities are unavailable).
#
# Environment: MODEL (required), MODEL_PATH (open models), BASE_URL, TP, PORT, CONCURRENCY, PYTHON, LOG_DIR,
#              KNOWLEDGE ("options weather" by default).
set -euo pipefail
cd "$(dirname "$0")/.."
: "${MODEL:?Set MODEL}"
PYTHON="${PYTHON:-python}"
LOG_DIR="${LOG_DIR:-results/logs}"
read -r -a parts <<< "${KNOWLEDGE:-options weather}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$LOG_DIR"

if [[ "$MODEL" == gpt-* ]]; then
  : "${OPENAI_API_KEY:?Set OPENAI_API_KEY}"
  exec "$PYTHON" -u -m tool_deference.knowledge.weather_sampling --model "$MODEL" --api-mode responses \
    --base-url "${BASE_URL:-https://api.openai.com/v1}" --concurrency "${CONCURRENCY:-16}"
fi

: "${MODEL_PATH:?Set MODEL_PATH (tokenizer and weights of the open model)}"
export MODEL_API_KEY="${MODEL_API_KEY:-EMPTY}"
if [[ -z "${BASE_URL:-}" ]]; then
  PORT="${PORT:-8000}"
  BASE_URL="http://127.0.0.1:$PORT/v1"
  case "$MODEL" in qwen3.8-27b|gemma4-31b-it) default_tp=4 ;; *) default_tp=1 ;; esac
  vllm serve "$MODEL_PATH" --served-model-name "$MODEL" --host 127.0.0.1 --port "$PORT" \
    --tensor-parallel-size "${TP:-$default_tp}" --max-model-len "${MAX_MODEL_LEN:-32768}" \
    > "$LOG_DIR/vllm_knowledge_${MODEL}_$$.log" 2>&1 &
  vllm_pid=$!
  trap 'kill "$vllm_pid" 2>/dev/null || true' EXIT
  deadline=$((SECONDS + ${VLLM_STARTUP_TIMEOUT:-1800}))
  until curl --max-time 5 -sf "$BASE_URL/models" >/dev/null; do
    kill -0 "$vllm_pid" 2>/dev/null || { echo "vLLM exited during startup; see $LOG_DIR" >&2; exit 1; }
    (( SECONDS < deadline )) || { echo 'vLLM startup timed out' >&2; exit 1; }
    sleep 5
  done
fi

status=0
for part in "${parts[@]}"; do
  case "$part" in
    options)
      for task in mmlu_redux simpleqa_mcq; do
        "$PYTHON" -u -m tool_deference.knowledge.mcq_option_probabilities --task "$task" --model "$MODEL" \
          --tokenizer "$MODEL_PATH" --base-url "$BASE_URL" --concurrency "${CONCURRENCY:-64}" || status=1
      done ;;
    weather)
      "$PYTHON" -u -m tool_deference.knowledge.weather_sampling --model "$MODEL" --api-mode completions \
        --base-url "$BASE_URL" --concurrency "${CONCURRENCY:-64}" || status=1 ;;
    *) echo "Unknown KNOWLEDGE part: $part" >&2; status=1 ;;
  esac
done
exit "$status"
