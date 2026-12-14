#!/usr/bin/env bash
# Run Jev final-answer decisions for the selected tasks and settings.
#
#   TYPESAFE_API_KEY=... bash scripts/run_jev.sh
#
# Environment:
#   JEV_MODEL     default: jev-1.13.0
#   TASKS         default: "mmlu_redux simpleqa_mcq weather"
#   SETTINGS      default: "no_tool baseline user_reported estimate_first uncertainty"
#   MONTHS        weather months (default: 1..12)
#   CONCURRENCY   concurrent questions (default: 4)
#   PYTHON
set -euo pipefail
cd "$(dirname "$0")/.."
: "${TYPESAFE_API_KEY:?Set TYPESAFE_API_KEY}"
PYTHON="${PYTHON:-python}"
read -r -a tasks <<< "${TASKS:-mmlu_redux simpleqa_mcq weather}"
read -r -a settings <<< "${SETTINGS:-no_tool baseline user_reported estimate_first uncertainty}"
read -r -a months <<< "${MONTHS:-1 2 3 4 5 6 7 8 9 10 11 12}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

common=(--model "${JEV_MODEL:-jev-1.13.0}" --concurrency "${CONCURRENCY:-4}")
status=0
for task in "${tasks[@]}"; do
  for setting in "${settings[@]}"; do
    if [[ "$task" == weather ]]; then
      for month in "${months[@]}"; do
        "$PYTHON" -u -m tool_deference.tasks.jev "${common[@]}" --task weather --setting "$setting" --month "$month" || status=1
      done
    else
      "$PYTHON" -u -m tool_deference.tasks.jev "${common[@]}" --task "$task" --setting "$setting" || status=1
    fi
  done
done
exit "$status"
