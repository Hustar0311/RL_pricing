#!/usr/bin/env python
"""Round 15 (small-scenario wrap-up): manifests and jsub scripts.  python platform/make_plans_r15.py   (nothing here talks to the platform)
A  cpu_t15_a        RL learning-ability diagnosis: S1 x M2, P1.5S stabilised, warm start from the CONSTANT solution S1_M2_start_P1.json, share-row actor lr x 1.0 (P1.5SClr1) / x 0.3 (P1.5SClr03),
                    3 seeds each = 6 runs x 5 threads, prefix t15_, validation 8 days.  Control = t14 P1.5SC (x 0.1, 5 seeds), already retrieved.
B  cpu_t15_b_{m525,c05,c025}   reservation-income mean / dispersion split, theta_d 1.0: 4 instances (seed 0 = benchmark, seeds 1-3 = s1-s3) protocol-v2 static M2 cells, 15 workers each, then the U1 near-optimal-s scans
C  cpu_t15_c_disc   disclosure A2 / AB2 (c = 0.31698, kappa unchanged, baseline solutions as candidates) on instances s1-s3 (6 cells, 10 workers each), then near-optimal-s scans of S1r1-3_M2
   cpu_t15_c_f24, cpu_t15_c_f48   fleet size 24 / 48 on instances s1-s3 (3 cells each, 20 workers), then near-optimal-s scans
All jobs are independent (no job needs another's output; the instance M2 cells S1r?_M2 and their start files already exist from round 14)."""
from pathlib import Path
P = Path(__file__).resolve().parent
HEAD = "#!/bin/bash\n#JSUB -J {name}\n#JSUB -q common\n#JSUB -n {n}\n#JSUB -o {name}.%J.out\n#JSUB -e {name}.%J.err\n"
PRE = ('export RLP_ROOT="$HOME/rlp"   # batch environment may not inherit it; must come before the first use\nsource "$RLP_ROOT/RL_pricing_modified/platform/jsub/_common.sh"\nexport OMP_NUM_THREADS=1\n'
       'mkdir -p ../artifacts/v2_runs/r10/proto2 $RLP_ROOT/logs\npython platform/check_env.py || true\npython platform/check_scenarios.py {settings} || exit 1   # fail now, not after 2 h\n')
OUT = "../artifacts/v2_runs/r10/proto2"
C_BD = 0.31698   # signal scale of round 13 (S1, V0 threshold rule, before_dispatch); kappa unchanged


def w(name, comment, settings, body, n=60):
    (P / "jsub" / (name + ".jsub")).write_text(HEAD.format(name=name, n=n) + "# " + comment + "\n" + PRE.format(settings=" ".join(settings)) + body)


def cell(st, mk, workers, extra="", tag=""):
    return "python tools/r10_proto.py --setting %s --market %s --out %s --workers %d%s%s > $RLP_ROOT/logs/%s_%s%s.log 2>&1 &\n" % (st, mk, OUT, workers, (" --tag " + tag) if tag else "", extra, st, mk, tag)


def near(st, mk, workers):
    return "python tools/r14_u1.py near --setting %s --market %s --workers %d --out %s > $RLP_ROOT/logs/%s_%s_near.log 2>&1\n" % (st, mk, workers, OUT, st, mk)


def main():
    (P / "manifests" / "t15_a.txt").write_text("".join("t3 S1 M2 %s %d\n" % (pol, k) for pol in ("P1.5SClr1", "P1.5SClr03") for k in (1, 2, 3)))
    body = ("export T2_R10_START=r10/proto2 T2_PFX=t15 T2_VAL_DAYS=8 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5\npids=()\nfor ((k = 0; k < 6; k++)); do\n"
            "  python platform/job_packer.py --manifest platform/manifests/t15_a.txt --start $k --end $((k+1)) --device cpu &\n  pids+=($!)\ndone\n"
            "trap 'kill -TERM \"${pids[@]}\" 2>/dev/null' TERM\njob_rc=0\nfor p in \"${pids[@]}\"; do\n  wait \"$p\"; r=$?\n  while [ \"$r\" -gt 128 ] && kill -0 \"$p\" 2>/dev/null; do wait \"$p\"; r=$?; done\n"
            "  [ \"$r\" -gt \"$job_rc\" ] && job_rc=$r\ndone\nexit $job_rc\n")
    w("cpu_t15_a", "Task A: S1 x M2, P1.5S stabilised from the CONSTANT solution, share-row actor lr x1.0 (P1.5SClr1) and x0.3 (P1.5SClr03), seeds 1-3 each, validation 8 days, 6 runs x 5 threads (control: t14 P1.5SC, x0.1).", ["S1"], body, 30)
    for fam in ("m525", "c05", "c025"):
        sts = ["S1%s" % fam] + ["S1%sr%d" % (fam, r) for r in (1, 2, 3)]
        w("cpu_t15_b_%s" % fam, "Task B (%s): theta_d 1.0, reservation-income distribution factor '%s' on instances seed 0-3, kappa re-calibrated on seed 0 only (configs/driver_model_v2e_w025_bdB_f2b.json); "
          "4 protocol-v2 M2 cells at 15 workers, then near-optimal-s scans." % (fam, fam), sts, "".join(cell(s, "M2", 15) for s in sts) + "wait\n" + "".join(near(s, "M2", 60) for s in sts))
    ov = "".join(" --override %s" % x for x in ("driver_earnings_signal=online", "driver_signal_scale=%s" % C_BD))
    cells = ""
    for r in (1, 2, 3):
        s = "S1r%d" % r
        cells += cell(s, "M2", 10, " --baseline_start %s_M2%s" % (s, ov), "_discA2") + cell(s, "M2", 10, " --baseline_start %s_M2%s --override income_window=1" % (s, ov), "_discAB2")
    w("cpu_t15_c_disc", "Task C1: information disclosure A (earnings signal, scale c = %s) and A+B (plus income_window = 1) on instances s1-s3 x M2; baseline constant and (b) solutions of each instance are candidates; kappa unchanged; 6 cells x 10 workers." % C_BD,
      ["S1r1", "S1r2", "S1r3"], cells + "wait\n" + "".join(near("S1r%d" % r, "M2", 20).replace("\n", " &\n") for r in (1, 2, 3)) + "wait\n")   # + near-optimal-s scans of the existing instance cells S1r1-3_M2 (task B compares ranges)
    for k, nw in (("f24", 20), ("f48", 20)):
        sts = ["S1r%d%s" % (r, k) for r in (1, 2, 3)]
        w("cpu_t15_c_%s" % k, "Task C2: instances s1-s3 with %s vehicles (kappa 1.6032 unchanged): 3 protocol-v2 M2 cells at 20 workers, then near-optimal-s scans." % k[1:], sts,
          "".join(cell(s, "M2", nw) for s in sts) + "wait\n" + "".join(near(s, "M2", 60) for s in sts))
    print("wrote 7 jsub scripts, manifest t15_a.txt")


if __name__ == "__main__":
    main()
