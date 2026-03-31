# Roshambo2 Integration

## Installation

### 1. Clone the repository

Roshambo2 is vendored inside the NovoMolGen repo as a git submodule / subdirectory:

```bash
cd /network/scratch/d/diego.calanzone/biogen-mila/NovoMolGen
git clone <roshambo2-repo-url> roshambo2
```

### 2. Load CUDA modules (Mila cluster)

Roshambo2 requires a working `nvcc` compiler and CUDA libraries. On the Mila cluster, load the relevant modules before building:

```bash
module load cuda/<version>
module load cudatoolkit/<version>
```

Make sure `nvcc` is on your `PATH` and the CUDA libraries are discoverable:

```bash
export PATH=/usr/local/cuda/bin:${PATH}
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH}
```

### 3. Install with CUDA backend

Roshambo2 uses a CMake build system to compile both a C++ and a CUDA extension. Install it via `pip` from the cloned directory:

```bash
cd roshambo2
UV_CACHE_DIR=$SCRATCH/.cache pip install .
```

This compiles two native extensions: `_roshambo2_cuda` (GPU backend) and `_roshambo2_cpp` (CPU backend). The CUDA backend is used at runtime by default.

---

## Integration into the NovoMolGen Pipeline

### Component: `RoshamboReward`

The integration lives in `src/eval/components/roshambo.py`. The `RoshamboReward` class:

1. Reads a reference molecule from an SDF file (`sdf_path`).
2. For each batch of generated SMILES:
   - Enumerates stereoisomers (up to `num_isomers`) and generates conformers (up to `num_confs`) in parallel via a `multiprocessing.Pool`.
   - Runs Roshambo2 shape+color (pharmacophore) overlay against the reference using the CUDA backend (`backend="cuda"`).
   - Returns the `tanimoto_combination` score (shape + color Tanimoto) for each input SMILES, zero for invalid/failed molecules.
3. Is registered in `MoleculeEvaluator` (`src/eval/molecule_evaluation.py`) under the task name `"roshambo2"`.

### Wiring in `src/main.py`

When `cfg.finetune.task_name == "roshambo2"`, `main.py` injects `roshambo_sdf_path` into the evaluator kwargs and strips it from the trainer config dict so it doesn't cause unknown-argument errors downstream (`src/main.py:132-158`).

---

## YAML Configuration

### Top-level experiment config (`configs/roshambo2.yaml`)

```yaml
defaults:
  - dataset: ZINC_1B_smiles_bpe_streaming
  - model: llama-157M
  - finetune: roshambo2          # points to configs/finetune/roshambo2.yaml
  - trainer: hf_trainer_one_epoch
  - _self_

finetune:
  checkpoint: "chandar-lab/NovoMolGen_157M_SMILES_BPE"
  n_jobs: 4                      # parallel workers for conformer generation
```

### Finetune config (`configs/finetune/roshambo2.yaml`)

Key parameters:

| Parameter | Default | Description |
|---|---|---|
| `task_name` | `"roshambo2"` | Must be `"roshambo2"` to activate the Roshambo2 reward |
| `roshambo_sdf_path` | `null` | **Must be overridden.** Path to the reference ligand SDF file |
| `n_jobs` | (from top-level) | Number of parallel CPU workers for conformer preparation |
| `num_confs` | 25 | Number of conformers generated per stereoisomer |
| `num_isomers` | 2 | Maximum number of stereoisomers to enumerate per molecule |
| `oracle_call_budget` | 256000 | Total number of reward evaluations before stopping |
| `penalty_coef` | 500 | Hill-climbing penalty coefficient |
| `sigma` | 140 | Hill-climbing sigma (reward shaping) |
| `experience_replay` | 32 | Size of the experience replay buffer |
| `prefill_experience_replay` | `false` | Whether to pre-fill the replay buffer |
| `wandb_tag` | `"roshambo2"` | WandB run tag |

### Minimal launch command

```bash
python src/main.py --config-name roshambo2 \
    finetune.roshambo_sdf_path=/path/to/reference_ligand.sdf \
    finetune.n_jobs=8
```

The only **required** override is `finetune.roshambo_sdf_path`; all other parameters have sensible defaults in `configs/finetune/roshambo2.yaml`.

---

## Launch Scripts

Two SLURM helper scripts live in `scripts/roshambo/`.

### `run_roshambo2.sh` — single-job SLURM script

Requests one Ampere 40 GB GPU, 8 CPUs, 32 GB RAM, up to 9 hours on the `long` partition.

Usage:

```bash
sbatch scripts/roshambo/run_roshambo2.sh /path/to/reference_ligand.sdf [extra hydra overrides...]
```

- The first positional argument is the SDF path, which is forwarded to `finetune.roshambo_sdf_path`.
- Sets up HuggingFace and Triton caches under `$SCRATCH/.cache`.
- Reads the current git branch and short commit hash and stamps them as WandB tags.
- The task name defaults to `roshambo2`; override with `ROSHAMBO_TASK_NAME=<name>` env var.
- Launches training via `accelerate launch src/main.py finetune --config_name=roshambo2.yaml`.

### `launch_roshambo2.sh` — batch launcher

Submits one SLURM job per target by iterating over a hardcoded list of SDF files in the `support/queries` directory:

```
bmsBTK_6O8I_bioactive.sdf
gsm_RO7185876_bioactive.sdf
BIIB68_bioactive.sdf
irak4_8UCC_bioactive.sdf
gsm_PF-06648671_bioactive.sdf
NimbusBTK_8S99_bioactive.sdf
```

For each SDF it:
1. Derives a URL-safe job slug from the filename.
2. Calls `sbatch` with per-job log files written to `scripts/roshambo/logs/`.
3. Sets `ROSHAMBO_TASK_NAME` to the SDF basename so WandB run names are target-specific.

Usage:

```bash
bash scripts/roshambo/launch_roshambo2.sh
```
