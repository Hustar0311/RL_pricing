#!/usr/bin/env python
"""Round 25 (discount 0.99 vs 0.999, 5 seeds each; platform/plans/R25_PLAN.md): manifests and jsub scripts.
  python platform/make_plans_r25.py   (nothing here talks to the platform)"""
from pathlib import Path

P = Path(__file__).resolve().parent
EXTRA = "--train_rng isolated --critic_target_tau 0.005 --log_update_stats --validate_at_start --keep_best_nonzero"
GROUPS = {"g99": "", "g999": " --gamma 0.999"}

JOB = """#!/bin/bash
#JSUB -J cpu_t25_{g}
#JSUB -q common
#JSUB -n 30
#JSUB -o cpu_t25_{g}.%J.out
#JSUB -e cpu_t25_{g}.%J.err
# Round 25 group {g}: S1 x M2, P1.5SC from the constant solution, seeds 1-5, 5 runs x 5 threads; then score best non-zero and last epochs.
export RLP_ROOT="$HOME/rlp"   # batch environment may not inherit it; must come before the first use
source "$RLP_ROOT/RL_pricing_modified/platform/jsub/_common.sh"
export OMP_NUM_THREADS=1
mkdir -p ../artifacts/v2_runs/r10/proto2 $RLP_ROOT/logs
python platform/check_env.py || true
python platform/check_scenarios.py S1 || exit 1   # fail now, not after an hour
export T2_R10_START=r10/proto2 T2_PFX=t25{g} T2_VAL_DAYS=8 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5
export T2_EXTRA="{extra}"
pids=()
for ((k = 0; k < 5; k++)); do
  python platform/job_packer.py --manifest platform/manifests/t25{g}.txt --start $k --end $((k+1)) --device cpu &
  pids+=($!)
done
trap 'kill -TERM "${{pids[@]}}" 2>/dev/null; exit 3' TERM
job_rc=0
for p in "${{pids[@]}}"; do
  wait "$p"; r=$?
  [ "$r" -gt "$job_rc" ] && job_rc=$r
done
pids=()
for k in 1 2 3 4 5; do
  python tools/r25_score.py --seed $k > $RLP_ROOT/logs/t25{g}_score_seed$k.log 2>&1 &
  pids+=($!)
done
for p in "${{pids[@]}}"; do wait "$p" || {{ [ "$job_rc" -gt 0 ] || job_rc=1; }}; done
echo "job exit $job_rc"; exit $job_rc
"""


def main():
    for g, gamma in GROUPS.items():
        (P / "manifests" / "t25{}.txt".format(g)).write_text("".join("t3 S1 M2 P1.5SC %d\n" % k for k in range(1, 6)))
        (P / "jsub" / "cpu_t25_{}.jsub".format(g)).write_text(JOB.format(g=g, extra=EXTRA + gamma))
    print("wrote 2 jsub scripts, 2 manifests")


if __name__ == "__main__":
    main()
