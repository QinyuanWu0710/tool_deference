#!/usr/bin/env bash
# Build Tables 1-4 and Figures 4-8 from local traces and knowledge outputs (no model calls).
# Usage: bash scripts/make_paper_outputs.sh [extra make_paper_outputs flags, e.g. --sft-pairs pairs.json]
set -euo pipefail
cd "$(dirname "$0")/.."
python -m tool_deference.analysis.make_paper_outputs \
  --traces "${TRACES:-results/traces}" \
  --knowledge "${KNOWLEDGE:-results/knowledge}" \
  --out "${OUT:-results/paper}" \
  "$@"
