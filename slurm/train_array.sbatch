#!/bin/bash
# SLURM job-array template for V2 training on the school GPU platform.
#   1) check everything first (no training):   python tools/batch_run.py plans/<plan>.json --dry_run
#   2) count the jobs N in the plan, then:     sbatch --array=0-$((N-1))%4 slurm/train_array.sbatch plans/<plan>.json
# One array task = one job of the plan (tools/batch_run.py --array_index); a task that was killed resumes from its
# newest checkpoint when it is submitted again; finished jobs are skipped.  Adjust partition / modules / paths below.
#SBATCH --job-name=rlp_v2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=slurm_logs/%x_%A_%a.out
set -euo pipefail
PLAN="${1:?usage: sbatch --array=0-N slurm/train_array.sbatch plans/<plan>.json}"
ROOT="${RLP_ROOT:-$PWD}"                 # directory containing RL_pricing_modified/
cd "$ROOT/RL_pricing_modified"
# module load cuda/12.1                  # site specific
# source "$ROOT/.venv/bin/activate"
export TMPDIR="${TMPDIR:-$ROOT/tmp}"; mkdir -p "$TMPDIR" "$ROOT/slurm_logs"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8   # needed by --deterministic on CUDA
python - <<'PY'
import torch; print("cuda available:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
PY
python tools/batch_run.py "$PLAN" --array_index "$SLURM_ARRAY_TASK_ID" \
    --registry "$ROOT/artifacts/v2_runs/registry.jsonl"
