#!/usr/bin/env bash
# Run ai-intelligibility as a SLURM array: one shard per task, then merge.
#   sbatch --array=0-7 examples/slurm_array.sh my_config.yaml
#   (when all tasks are done)  ai-intelligibility merge -c my_config.yaml
# Fill in the account/partition for your cluster; ask for a GPU if the config has
# round trips.
#SBATCH --job-name=aii
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=12:00:00
#SBATCH --output=logs/aii_%A_%a.out
set -euo pipefail
CONFIG="${1:?usage: sbatch --array=0-(N-1) slurm_array.sh CONFIG}"
N="${SLURM_ARRAY_TASK_COUNT:?run as an array job}"
I="${SLURM_ARRAY_TASK_ID}"
mkdir -p logs
# Activate your environment here, e.g.: source .venv/bin/activate
# A judge key, if any, comes from the environment you submit from (never from this file).
# Paid judging runs only within judge.max_usd in the config (no --yes here on purpose).
ai-intelligibility run -c "$CONFIG" --shard "$I/$N"
