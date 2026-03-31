#!/usr/bin/env bash
#SBATCH -J biogen-roshambo2
#SBATCH --nodes=1
#SBATCH --gres=gpu:40gb:1
#SBATCH --constraint ampere
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --partition=long
#SBATCH --time=9:00:00

set -euo pipefail

GPUS="${GPUS:-1}"

WANDB_ENTITY="${WANDB_ENTITY:-diegos-mila}"
WANDB_PROJECT="${WANDB_PROJECT:-chem-llm-pipeline}"
WANDB_MODE="${WANDB_MODE:-online}"
CONFIG_NAME="${CONFIG_NAME:-roshambo2.yaml}"
export HF_HOME=$SCRATCH/.cache
export TRITON_CACHE_DIR=$SCRATCH/.cache/triton

# First positional arg is the SDF path
sdf_path="$1"
shift

repo_root="/home/mila/d/diego.calanzone/scratch/biogen-mila/NovoMolGen"
cd "$repo_root"
source "${repo_root}/.venv/bin/activate"

branch="$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo no-git-branch)"
branch="${branch//\//-}"
short_commit="$(git rev-parse --short HEAD 2>/dev/null || echo no-git-commit)"

task_name="${ROSHAMBO_TASK_NAME:-roshambo2}"

export WANDB_ENTITY WANDB_PROJECT WANDB_MODE
export WANDB_TAGS="${branch},${short_commit},roshambo2,${task_name}"
export WANDB_NAME="roshambo2-${task_name}"

echo "Running roshambo2 with SDF: $sdf_path  (GPUs: $GPUS)"
echo "Config: $CONFIG_NAME"

accelerate launch \
    --num_processes "$GPUS" \
    --mixed_precision no \
    src/main.py finetune \
      --config_name="$CONFIG_NAME" \
      --finetune.task_name="roshambo2" \
      --finetune.roshambo_sdf_path="$sdf_path" \
      "$@"

# --finetune.checkpoint="ddidacus/smolgen-pubchem-135M-base-BPE" \
