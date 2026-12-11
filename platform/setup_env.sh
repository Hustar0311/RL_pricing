#!/bin/bash
# One-time environment on the school platform (user space only, no root).  Conda is used because the nodes run glibc 2.17 (RedHat 7.8):
# conda/pip binary wheels are fine, self-compiled binaries are not.  Home directories and conda environments are NOT shared between the
# `common` (CPU) and `gpu_old` (GPU) resource pools -> run this script once per pool (login node of that pool), with the same <ROOT> layout.
# Usage: bash RL_pricing_modified/platform/setup_env.sh <ROOT> [cu118|cu121]     (omit the CUDA tag for the CPU pool)
set -euo pipefail
ROOT="${1:?usage: setup_env.sh <ROOT> [cu118|cu121]}"; CU="${2:-}"
mkdir -p "$ROOT" && cd "$ROOT"
if ! command -v conda >/dev/null 2>&1; then
  # Miniconda installer must already be uploaded (the nodes may have no internet): bash Miniconda3-latest-Linux-x86_64.sh -b -p "$ROOT/miniconda3"
  [ -x "$ROOT/miniconda3/bin/conda" ] || { echo "install Miniconda into $ROOT/miniconda3 first (see platform/README.md)"; exit 1; }
  source "$ROOT/miniconda3/etc/profile.d/conda.sh"
fi
conda create -y -n rlp python=3.8
conda activate rlp
pip install --upgrade pip
pip install numpy==1.24.3 scipy==1.10.1 pandas==2.0.3 tensorboard
if [ -z "$CU" ]; then
  pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cpu
else
  # GPU pool: driver < 525 -> cu118 wheel, otherwise cu121 (check with `nvidia-smi` inside a GPU job; the login node has no GPU)
  pip install torch==2.4.1 --index-url "https://download.pytorch.org/whl/$CU"
fi
mkdir -p tmp artifacts/v2_runs logs
python RL_pricing_modified/platform/check_env.py || true
