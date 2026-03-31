#!/usr/bin/env bash
set -euo pipefail

GPUS="${GPUS:-1}"

WANDB_ENTITY="${WANDB_ENTITY:-diegos-mila}"
WANDB_PROJECT="${WANDB_PROJECT:-chem-llm-pipeline}"
WANDB_MODE="${WANDB_MODE:-online}"
CONFIG_NAME="${CONFIG_NAME:-augment_hc_trainer_pmo_300M_SMILES_BPE.yaml}"
export HF_HOME=$SCRATCH/.cache

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <task_name> [extra finetune args...]" >&2
  exit 1
fi

task="$1"
shift

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_root"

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
