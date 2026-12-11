# sourced by the job scripts: environment of one job (edit ROOT once)
export RLP_ROOT="${RLP_ROOT:-$HOME/rlp}"
source "$RLP_ROOT/miniconda3/etc/profile.d/conda.sh"; conda activate rlp
export TMPDIR="$RLP_ROOT/tmp"; mkdir -p "$TMPDIR" "$RLP_ROOT/logs"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}" MKL_NUM_THREADS="${OMP_NUM_THREADS:-8}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "$RLP_ROOT/RL_pricing_modified"
