#!/bin/bash
# Platform environment: run once.  Usage: bash RL_pricing_modified/platform/setup_env.sh <ROOT>   (ROOT holds RL_pricing_modified/, RL_pricing_baseline/, scenarios/, artifacts/)
set -euo pipefail
ROOT="${1:?usage: setup_env.sh <ROOT>}"
cd "$ROOT"
python3.8 -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install numpy==1.24.3 scipy==1.10.1 pandas==2.0.3 tensorboard   # versions as on the local machine
pip install torch==2.4.1   # pick the wheel index that matches the cluster CUDA, e.g. --index-url https://download.pytorch.org/whl/cu121
mkdir -p tmp artifacts/v2_runs slurm_logs
python - <<'PY'
import torch, numpy, scipy, pandas
print("torch", torch.__version__, "cuda", torch.cuda.is_available(), "numpy", numpy.__version__, "scipy", scipy.__version__, "pandas", pandas.__version__)
PY
