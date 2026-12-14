#!/usr/bin/env bash
# Example SLURM wrapper around scripts/run_open_model.sh. Adjust partition, GPUs and time to your cluster.
#
#   mkdir -p results/logs
#   MODEL=qwen3-4b-it MODEL_PATH=/path/to/checkpoint sbatch --export=ALL scripts/slurm/run_open_model.sbatch
#   MODEL=qwen3.8-27b MODEL_PATH=/path/to/checkpoint sbatch --export=ALL --gres=gpu:4 scripts/slurm/run_open_model.sbatch
#SBATCH --job-name=tool-deference
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
export PORT="${PORT:-$((8000 + ${SLURM_JOB_ID:-0} % 1000))}"
exec bash scripts/run_open_model.sh
