#!/usr/bin/env bash
#SBATCH -J biogen-mila
#SBATCH --nodes=1
#SBATCH --gres=gpu:40gb:1
#SBATCH --constraint ampere
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --partition=long
#SBATCH --time=1:00:00

set -euo pipefail

GPUS="${GPUS:-1}"

WANDB_ENTITY="${WANDB_ENTITY:-diegos-mila}"
WANDB_PROJECT="${WANDB_PROJECT:-chem-llm-pipeline}"
WANDB_MODE="${WANDB_MODE:-online}"
CONFIG_NAME="${CONFIG_NAME:-finetune_PMO_ZINC_1B_bpe_smiles_llama-300M.yaml}"
export HF_HOME=$SCRATCH/.cache
export TRITON_CACHE_DIR=$SCRATCH/.cache/triton 

task="Mestranol_Similarity"

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"
source .venv/bin/activate

branch="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo no-git-branch)"
branch="${branch//\//-}"
short_commit="$(git rev-parse --short HEAD 2>/dev/null || echo no-git-commit)"
slug="$(printf '%s' "$task" | tr '[:upper:]' '[:lower:]' | tr ' ' '-' | tr -cd 'a-z0-9_-')"

export WANDB_ENTITY WANDB_PROJECT WANDB_MODE
export WANDB_TAGS="${branch},${short_commit},${slug}"

echo "Running task: $task  (GPUs: $GPUS)"
echo "Config: $CONFIG_NAME"

accelerate launch \
    --num_processes "$GPUS" \
    --mixed_precision no \
    src/main.py finetune \
      --config_name="$CONFIG_NAME" \
      --finetune.task_name="$task" \
      "$@"
