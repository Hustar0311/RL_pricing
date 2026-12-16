#!/usr/bin/env python
"""Round 11 follow-up 2 (static only, prefix t13): jsub scripts.  python platform/make_plans_r13.py   (nothing here talks to the platform)
  cpu_t13_disc       S1 x M2 disclosure re-solve with the baseline solutions as candidates and c re-calibrated under before_dispatch (c = 0.31698; kappa unchanged):
                     cells S1_M2_discA2, _discB2, _discAB2, 20 workers each
  cpu_t13_cap{4,5}_{S0,S1}  price upper bound 4.0 / 5.0: {M0, T3c, M3, M2} x one setting, 15 workers per cell; cells <setting>_<market>_pmax4 / _pmax5; baseline solution (cap 3.0) is a candidate"""
from pathlib import Path
P = Path(__file__).resolve().parent
HEAD = "#!/bin/bash\n#JSUB -J {name}\n#JSUB -q common\n#JSUB -n 60\n#JSUB -o {name}.%J.out\n#JSUB -e {name}.%J.err\n"
PRE = 'export RLP_ROOT="$HOME/rlp"   # batch environment may not inherit it; must come before the first use\nsource "$RLP_ROOT/RL_pricing_modified/platform/jsub/_common.sh"\nexport OMP_NUM_THREADS=1\nmkdir -p ../artifacts/v2_runs/r10/proto2 $RLP_ROOT/logs\npython platform/check_env.py || true\n'
OUT = "../artifacts/v2_runs/r10/proto2"
C_BD = 0.31698   # S1, V0 threshold rule, before_dispatch (tools/signal_calibrate.py --timing before_dispatch --c_only): target 19.898 online vehicles reached 19.912


def cmd(st, mk, w, tag, extra):
    return "python tools/r10_proto.py --setting %s --market %s --out %s --workers %d --tag %s --baseline_start %s_%s%s > $RLP_ROOT/logs/%s_%s%s.log 2>&1 &\n" % (st, mk, OUT, w, tag, st, mk, extra, st, mk, tag)


def w(name, comment, body):
    (P / "jsub" / (name + ".jsub")).write_text(HEAD.format(name=name) + "# " + comment + "\n" + PRE + body + "wait\n")


def main():
    ov = lambda *kv: "".join(" --override %s" % x for x in kv)
    sc = "driver_earnings_signal=online", "driver_signal_scale=%s" % C_BD
    w("cpu_t13_disc", "S1 x M2 disclosure re-solve: baseline (b)/constant solutions are candidates, signal scale c = %s (recalibrated under before_dispatch), kappa unchanged. Cells _discA2, _discB2, _discAB2." % C_BD,
      cmd("S1", "M2", 20, "_discA2", ov(*sc)) + cmd("S1", "M2", 20, "_discB2", ov("income_window=1")) + cmd("S1", "M2", 20, "_discAB2", ov(*sc, "income_window=1")))
    n = 1
    for cap in (4, 5):
        for st in ("S0", "S1"):
            w("cpu_t13_cap%d_%s" % (cap, st), "Price cap %d.0 (protocol v2 otherwise; baseline cap-3.0 solution is a candidate): %s x {M0, T3c, M3, M2}, 15 workers per cell." % (cap, st),
              "".join(cmd(st, mk, 15, "_pmax%d" % cap, " --pmax %d" % cap) for mk in ("M0", "T3c", "M3", "M2")))
    print("wrote 5 jobs")


if __name__ == "__main__":
    main()
