#!/usr/bin/env bash
# Run the selected tasks and settings for a GPT model through the OpenAI Responses API
# (reasoning effort none, provider-default temperature).
#
#   OPENAI_API_KEY=... MODEL=gpt-5.6-luna bash scripts/run_api_model.sh
#
# Environment:
#   MODEL         gpt-5.6-luna or gpt-5.6-sol (default: gpt-5.6-luna)
#   BASE_URL      default: https://api.openai.com/v1
#   TASKS         default: "mmlu_redux simpleqa_mcq weather"
#   SETTINGS      default: all paper settings
#   MONTHS        weather months (default: 1..12)
#   CONCURRENCY   concurrent requests per run (default: 1)
#   PYTHON
set -euo pipefail
cd "$(dirname "$0")/.."
: "${OPENAI_API_KEY:?Set OPENAI_API_KEY}"
MODEL="${MODEL:-gpt-5.6-luna}"
case "$MODEL" in gpt-*) ;; *) echo "run_api_model.sh expects a GPT model, got: $MODEL" >&2; exit 2 ;; esac
PYTHON="${PYTHON:-python}"
read -r -a tasks <<< "${TASKS:-mmlu_redux simpleqa_mcq weather}"
read -r -a settings <<< "${SETTINGS:-no_tool baseline user_reported estimate_first uncertainty cot}"
read -r -a months <<< "${MONTHS:-1 2 3 4 5 6 7 8 9 10 11 12}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

# A failed request stops the run; rerunning the same command resumes from the trace file.
common=(--model "$MODEL" --base-url "${BASE_URL:-https://api.openai.com/v1}" --api-mode responses
        --request-retries 0 --fail-fast --concurrency "${CONCURRENCY:-1}")
for task in "${tasks[@]}"; do
  for setting in "${settings[@]}"; do
    if [[ "$task" == weather ]]; then
      for month in "${months[@]}"; do
        "$PYTHON" -u -m tool_deference.tasks.weather "${common[@]}" --setting "$setting" --month "$month"
      done
    else
      # The GPT SimpleQA-MCQ Baseline used one forced call followed by a tool-free final turn.
      forced=loop
      [[ "$task" == simpleqa_mcq && "$setting" == baseline ]] && forced=once
      "$PYTHON" -u -m "tool_deference.tasks.$task" "${common[@]}" --setting "$setting" --forced "$forced"
    fi
  done
done
