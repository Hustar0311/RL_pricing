#!/usr/bin/env python
"""Round 11 follow-up (small scenes): manifests and jsub scripts for T3c (single-sided bounded rationality), T4 (S2/S3 static) and the T7 re-solves.  python platform/make_plans_r12.py
Nothing here talks to the platform.  Prefix t12.
 A  static (common, 60 cores): cpu_t12_static_t3c   S0/S1 x {M3 passenger-side only, T3c driver-side only}, protocol v2, 15 workers per cell
                               cpu_t12_static_t4    S2, S3 x M2, protocol v2, 30 workers per cell
                               cpu_t12_static_t7    S1 x M2 re-solved under disclosure A / B / A+B (tools/r10_proto.py --override), 20 workers per cell
 B  RL (common, 60 cores, 10 packers x 5 threads): cpu_t12_rl_00..03  manifest t12_t3c.txt (4 cells x {P0, P2S} x 5 seeds = 40 runs, 10 per job)"""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]; P = ROOT / "platform"
HEAD = "#!/bin/bash\n#JSUB -J {name}\n#JSUB -q common\n#JSUB -n 60\n#JSUB -o {name}.%J.out\n#JSUB -e {name}.%J.err\n"
PRE = 'export RLP_ROOT="$HOME/rlp"   # batch environment may not inherit it; must come before the first use\nsource "$RLP_ROOT/RL_pricing_modified/platform/jsub/_common.sh"\n'
OUT = "../artifacts/v2_runs/r10/proto2"
C_S1 = 0.30679240346603515


def w(name, comment, body):
    (P / "jsub" / (name + ".jsub")).write_text(HEAD.format(name=name) + "# " + comment + "\n" + PRE + body)


def cell(setting, market, workers, extra="", tag=""):
    return "python tools/r10_proto.py --setting %s --market %s --out %s --workers %d%s%s > $RLP_ROOT/logs/%s_%s%s.log 2>&1 &\n" % (
        setting, market, OUT, workers, (" --tag " + tag) if tag else "", extra, setting, market, tag)


def main():
    env = "export OMP_NUM_THREADS=1\nmkdir -p %s $RLP_ROOT/logs\npython platform/check_env.py || true\n" % OUT
    w("cpu_t12_static_t3c", "Protocol-v2 static search of the four single-sided cells (S0, S1 x M3 passenger-side only, T3c driver-side only), 15 workers each.  Outputs <cell>.json and <cell>_start_{P0,P1,b}.json in " + OUT,
      env + "".join(cell(s, m, 15) for s in ("S0", "S1") for m in ("M3", "T3c")) + "wait\n")
    w("cpu_t12_static_t4", "T4: protocol-v2 static search of S2 (theta_d 0.3) and S3 (theta_d 0.1) under M2 (kappa from the bdB preset: 3.6148 / 10.8133), 30 workers each.",
      env + cell("S2", "M2", 30) + cell("S3", "M2", 30) + "wait\n")
    ov = lambda *kv: "".join(" --override %s" % x for x in kv)
    w("cpu_t12_static_t7", "T7: S1 x M2 constant and (b) RE-SOLVED under the disclosure counterfactuals (A: online hourly-pay signal, c = %.4f; B: income_window = 1; A+B), 20 workers each, cells S1_M2_discA / _discB / _discAB." % C_S1,
      env + cell("S1", "M2", 20, ov("driver_earnings_signal=online", "driver_signal_scale=%.6f" % C_S1), "_discA") + cell("S1", "M2", 20, ov("income_window=1"), "_discB")
      + cell("S1", "M2", 20, ov("driver_earnings_signal=online", "driver_signal_scale=%.6f" % C_S1, "income_window=1"), "_discAB") + "wait\n")
    lines = ["t3 %s %s %s %d" % (s, m, p, k) for s in ("S0", "S1") for m in ("M3", "T3c") for p in ("P0", "P2S") for k in range(1, 6)]
    assert len(lines) == 40
    (P / "manifests" / "t12_t3c.txt").write_text("\n".join(lines) + "\n")
    for j in range(4):
        s, e = j * 10, (j + 1) * 10
        body = ("export T2_R10_START=r10/proto2 T2_PFX=t12 T2_VAL_DAYS=8 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5\npython platform/check_env.py || true\npids=()\nfor ((k = %d; k < %d; k++)); do\n"
                "  python platform/job_packer.py --manifest platform/manifests/t12_t3c.txt --start $k --end $((k+1)) --device cpu &\n  pids+=($!)\ndone\n"
                "trap 'kill -TERM \"${pids[@]}\" 2>/dev/null' TERM\njob_rc=0\nfor p in \"${pids[@]}\"; do\n  wait \"$p\"; r=$?\n  while [ \"$r\" -gt 128 ] && kill -0 \"$p\" 2>/dev/null; do wait \"$p\"; r=$?; done\n  [ \"$r\" -gt \"$job_rc\" ] && job_rc=$r\ndone\nexit $job_rc\n") % (s, e)
        w("cpu_t12_rl_%02d" % j, "T3c RL batch job %d of 4: lines %d..%d of t12_t3c.txt (10 runs, 5 threads each).  Needs the static starts of cpu_t12_static_t3c.  Prefix t12, 8 validation days." % (j, s, e - 1), body)
    print("wrote 3 static + 4 RL jobs, 40-line manifest")


if __name__ == "__main__":
    main()
