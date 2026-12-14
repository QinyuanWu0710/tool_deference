#!/usr/bin/env bash
# Rebuild the datasets under data/ and the source-page cache under data/cache/ (network access required).
#
#   bash scripts/prepare_data.sh                     # every step
#   STEPS="web_pages" bash scripts/prepare_data.sh   # a subset of: mmlu_redux simpleqa_mcq web_pages weather_history
#
# The shipped data/ files are what the paper used; mmlu_redux, simpleqa_mcq and weather_history overwrite them.
# simpleqa_mcq generates the distractors with GPT-5.6-Luna and needs OPENAI_API_KEY; questions already in
# data/cache/simpleqa_distractors.json are not regenerated.
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
read -r -a steps <<< "${STEPS:-mmlu_redux simpleqa_mcq web_pages weather_history}"

for step in "${steps[@]}"; do
  echo "== $step"
  case "$step" in
    mmlu_redux)      "$PYTHON" -m tool_deference.data.build_mmlu_redux --overwrite ;;
    simpleqa_mcq)    : "${OPENAI_API_KEY:?Set OPENAI_API_KEY for distractor generation}"
                     "$PYTHON" -m tool_deference.data.build_simpleqa_mcq ;;
    web_pages)       "$PYTHON" -m tool_deference.data.build_web_page_cache ;;
    weather_history) "$PYTHON" -m tool_deference.data.build_weather_history ;;
    *) echo "Unknown step: $step" >&2; exit 2 ;;
  esac
done
