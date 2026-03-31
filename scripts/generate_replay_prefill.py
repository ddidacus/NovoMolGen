#!/usr/bin/env python
"""
Generate the top-k molecules per PMO task from the pre-scored dataset and
save them as CSV files.  The output is the ground-truth prefill data used
by `_preload_experience_buffer` when `prefill_experience_replay: true`.

Usage
-----
    python scripts/generate_replay_prefill.py \
        --output_dir data/replay_prefill

Optional overrides
------------------
    --dataset_name   HuggingFace path (default: MolGen/ZINC_250K_prop)
    --split          Dataset split    (default: train)
    --smiles_column  Column for SMILES (default: SMILES)
    --top_k          How many molecules per task (default: 100)
    --tasks          Subset of tasks to process (default: all 23 PMO tasks)

Output
------
    <output_dir>/<Task_Name>_top<k>.csv   one file per task
    Each CSV has two columns: SMILES, score   (sorted descending by score)
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset


PMO_TASKS = [
    "Albuterol_Similarity",
    "Amlodipine_MPO",
    "Celecoxib_Rediscovery",
    "DRD2",
    "Deco Hop",
    "Fexofenadine_MPO",
    "GSK3B",
    "Isomers_C7H8N2O2",
    "Isomers_C9H10N2O2PF2Cl",
    "JNK3",
    "Median 1",
    "Median 2",
    "Mestranol_Similarity",
    "Osimertinib_MPO",
    "Perindopril_MPO",
    "QED",
    "Ranolazine_MPO",
    "Scaffold Hop",
    "Sitagliptin_MPO",
    "Thiothixene_Rediscovery",
    "Troglitazone_Rediscovery",
    "Zaleplon_MPO",
]


def _resolve_column(task: str, column_names: list[str]) -> str | None:
    """Return the dataset column that corresponds to *task*, or None.

    Tries exact match, then the space↔underscore swap.
    """
    if task in column_names:
        return task
    alt = task.replace("_", " ") if "_" in task else task.replace(" ", "_")
    if alt in column_names:
        return alt
    return None


def main():
    parser = argparse.ArgumentParser(
        description="Save top-k molecules per PMO task from a pre-scored HF dataset."
    )
    parser.add_argument(
        "--dataset_name",
        default="MolGen/ZINC_250K_prop",
        help="HuggingFace dataset identifier (default: MolGen/ZINC_250K_prop)",
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Dataset split to use (default: train)",
    )
    parser.add_argument(
        "--smiles_column",
        default="SMILES",
        help="Column name for SMILES strings (default: SMILES)",
    )
    parser.add_argument(
        "--output_dir",
        required=True,
        help="Directory where per-task CSV files will be written",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=100,
        help="Number of top-scoring molecules to keep per task (default: 100)",
    )
    parser.add_argument(
        "--tasks",
        nargs="*",
        default=None,
        help=(
            "Space-separated list of task names to process. "
            "Accepts both underscore and space variants (e.g. 'Deco_Hop' or 'Deco Hop'). "
            "Default: all 22 PMO tasks."
        ),
    )
    args = parser.parse_args()

    tasks = args.tasks if args.tasks else PMO_TASKS
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading dataset '{args.dataset_name}' (split={args.split}) …")
    ds = load_dataset(args.dataset_name, split=args.split, num_proc=1)
    print(f"  {len(ds):,} rows  |  columns: {ds.column_names}\n")

    if args.smiles_column not in ds.column_names:
        raise ValueError(
            f"SMILES column '{args.smiles_column}' not found in dataset. "
            f"Available columns: {ds.column_names}"
        )

    smiles_all = np.array(ds[args.smiles_column])
    skipped: list[str] = []
    processed: list[str] = []

    for task in tasks:
        col = _resolve_column(task, ds.column_names)
        if col is None:
            print(f"[SKIP] '{task}' — not found as a dataset column.")
            skipped.append(task)
            continue

        scores = torch.tensor(ds[col], dtype=torch.float32)
        k = min(args.top_k, len(scores))
        top_scores, top_idx = scores.topk(k, largest=True, sorted=True)
        top_smiles = smiles_all[top_idx.numpy()].tolist()

        # Use the underscore form as the file-name stem
        safe_name = task.replace(" ", "_")
        out_path = output_dir / f"{safe_name}_top{k}.csv"

        with open(out_path, "w") as fh:
            fh.write("SMILES,score\n")
            for smi, sc in zip(top_smiles, top_scores.tolist()):
                fh.write(f"{smi},{sc:.6f}\n")

        avg = top_scores.mean().item()
        print(
            f"[OK]  {task:<40s}  "
            f"top-1={top_scores[0]:.4f}  avg={avg:.4f}  "
            f"→ {out_path.name}"
        )
        processed.append(task)

    print(f"\n{'='*60}")
    print(f"Processed : {len(processed)} tasks")
    if skipped:
        print(f"Skipped   : {len(skipped)} tasks — {skipped}")
    print(f"Output dir: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
