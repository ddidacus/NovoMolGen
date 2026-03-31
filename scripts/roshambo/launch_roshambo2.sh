#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
log_dir="$script_dir/logs"
mkdir -p "$log_dir"

query_dir="/home/mila/d/diego.calanzone/scratch/biogen-mila/support/queries"
sdf_files=(
  "$query_dir/bmsBTK_6O8I_bioactive.sdf"
  "$query_dir/gsm_RO7185876_bioactive.sdf"
  "$query_dir/BIIB68_bioactive.sdf"
  "$query_dir/irak4_8UCC_bioactive.sdf"
  "$query_dir/gsm_PF-06648671_bioactive.sdf"
  "$query_dir/NimbusBTK_8S99_bioactive.sdf"
)

for sdf_path in "${sdf_files[@]}"; do
  name="$(basename "$sdf_path" .sdf)"
  slug="$(printf '%s' "$name" | tr '[:upper:]' '[:lower:]' | tr ' ' '-' | tr -cd 'a-z0-9_-')"
  sbatch \
    --job-name="roshambo2-${slug}" \
    --output="${log_dir}/roshambo2-${slug}_%j.out" \
    --error="${log_dir}/roshambo2-${slug}_%j.err" \
    --export="ALL,ROSHAMBO_TASK_NAME=${name}" \
    "$script_dir/run_roshambo2.sh" "$sdf_path"
done
