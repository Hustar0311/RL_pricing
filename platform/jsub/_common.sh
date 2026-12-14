# sourced by the job scripts: environment of one job.  Account 2025122073 on ln03; env `rlp` installed 2026-12-14 (Miniforge, offline wheels), shared by `common` and `gpu_old`.
export RLP_ROOT="${RLP_ROOT:-$HOME/rlp}"
source "$RLP_ROOT/miniconda3/bin/activate" rlp
export PYTHONNOUSERSITE=1
export TMPDIR="$RLP_ROOT/tmp" TEMP="$RLP_ROOT/tmp" TMP="$RLP_ROOT/tmp"; mkdir -p "$TMPDIR" "$RLP_ROOT/logs"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export T2_R10=1     # round 10: t10_* runs = before_dispatch + target-B kappa (preset sd_v2e_w025_bdB), warm starts from artifacts/v2_runs/r10/static_B
cd "$RLP_ROOT/RL_pricing_modified"
