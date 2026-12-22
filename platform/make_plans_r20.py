#!/usr/bin/env python
"""Round 20 (small-scenario supplements, price / share decomposition, NYC-30 supply sensitivity): jsub scripts.  python platform/make_plans_r20.py [--kappa_json FILE]   (nothing here talks to the platform)
  cpu_t20_a     P1-a: theta_d 0.3 / 0.5 on instances s1-s3 (6 cells, 10 workers each), then their near-optimal-s scans
  cpu_t20_c1    P1-c: S1 q = 0 / 0.25 / 0.5 / 0.75 (kappa fixed 1.6032) and s1 q = 0.25 / 0.5, then the decomposition of S1 q = 0 (needs the q = 0 cell of the same job)
  cpu_t20_c2    P1-c: s1 q = 0.75, s2 q = 0.25 / 0.5 / 0.75, s3 q = 0.25 / 0.5
  cpu_t20_c3    P1-c: s3 q = 0.75; P2-a: Delta kappa = 0, q = 0 on S1 / s1-s3 (kappa fixed 1.6032); then P1-b: near-optimal-s scans of S1r1-3t01
  cpu_t20_c4    P2-a supplement: Delta kappa = 0, q = 1 (kappa fixed) on S1 / s1-s3
  cpu_t20_d     P1-d: decomposition B / C of the benchmark (q = 1) on 4 instances and of q = 0 on s1-s3 (7 cells x 8 workers)
  cpu_t20_nyc   P2-b: nyc30_sb theta_d x 0.5 and reservation dispersion x 0.5 (2 cells on 60 cores, one after the other) + near-optimal-s scans
Batch 1 = a, c1, c2, c3, c4, d (small scenario); batch 2 = nyc (or nyc_thd alone) after batch 1 is billed.  All jobs are independent.  New cells go to artifacts/v2_runs/r20/; inputs of the decomposition / scans are uploaded to artifacts/v2_runs/r20/src and r20/proto2 (RETRIEVE / upload list in R20_PLAN.md)."""
import argparse, json
from pathlib import Path

P = Path(__file__).resolve().parent
WS = P.parents[1]
OUT = "../artifacts/v2_runs/r20/proto2"
NYC_OUT = "../artifacts/v2_runs/r20/proto2_nyc"
SRC = "../artifacts/v2_runs/r20/src"
DEC = "../artifacts/v2_runs/r20/decomp"
HEAD = "#!/bin/bash\n#JSUB -J {name}\n#JSUB -q common\n#JSUB -n {n}\n#JSUB -o {name}.%J.out\n#JSUB -e {name}.%J.err\n"
PRE = ('export RLP_ROOT="$HOME/rlp"   # batch environment may not inherit it; must come before the first use\nsource "$RLP_ROOT/RL_pricing_modified/platform/jsub/_common.sh"\nexport OMP_NUM_THREADS=1\n'
       'mkdir -p {out} {nyc} {dec} $RLP_ROOT/logs\npython platform/check_env.py || true\n')
TAIL = 'rc=0; for p in "${{pids[@]}}"; do wait "$p" || rc=1; done; pids=()\n'
THETA = {"t03": (0.3, 3.9148), "t05": (0.5, 2.7)}


def w(name, comment, settings, body, n=60):
    check = ("python platform/check_scenarios.py %s || exit 1   # fail now, not after 2 h\n" % " ".join(settings)) if settings else ""
    (P / "jsub" / (name + ".jsub")).write_text(HEAD.format(name=name, n=n) + "# " + comment + "\n" + PRE.format(out=OUT, nyc=NYC_OUT, dec=DEC) + check + "rc=0; pids=()\n" + body + 'echo "job exit $rc"; exit $rc\n')


def bg(cmd, log):
    return "%s > $RLP_ROOT/logs/%s.log 2>&1 &\npids+=($!)\n" % (cmd, log)


def fg(cmd, log):
    return "%s > $RLP_ROOT/logs/%s.log 2>&1 || rc=1\n" % (cmd, log)


JOIN = 'for p in "${pids[@]}"; do wait "$p" || rc=1; done; pids=()\n'


def cell(st, workers, extra="", tag=""):
    return bg("python tools/r10_proto.py --setting %s --market M2 --out %s --workers %d%s%s" % (st, OUT, workers, (" --tag " + tag) if tag else "", extra), "%s_M2%s" % (st, tag))


def near(st, workers, tag="", extra="", background=True):
    cmd = "python tools/r14_u1.py near --setting %s --market M2 --workers %d --out %s%s%s" % (st, workers, OUT, (" --tag " + tag) if tag else "", extra)
    return (bg if background else fg)(cmd, "%s_M2%s_near" % (st, tag))


def decomp(cell_, st, src, workers, background=True):
    cmd = "python tools/r20_decomp.py --cell %s --setting %s --src %s --out %s --workers %d" % (cell_, st, src, DEC, workers)
    return (bg if background else fg)(cmd, "%s_decomp" % cell_)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--kappa_json", default=str(WS / "artifacts/v2_runs/r20/nyc_kappa.json")); a = ap.parse_args()
    k = json.loads(Path(a.kappa_json).read_text())
    body = ""
    for r in (1, 2, 3):
        for t, (th, kap) in THETA.items():
            body += cell("S1r%d" % r, 10, " --kmean %s --override beta_driver=%s" % (kap, th), "_" + t)
    body += JOIN + "".join(near("S1r%d" % r, 10, "_" + t, " --override beta_driver=%s --override driver_kappa_mean=%s" % THETA[t]) for r in (1, 2, 3) for t in THETA) + JOIN
    w("cpu_t20_a", "P1-a: theta_d 0.3 / 0.5 on instances s1-s3 with the S1 kappa (3.9148 / 2.7); 6 protocol-v2 cells x 10 workers, then the 6 near-optimal-s scans.", ["S1r1", "S1r2", "S1r3"], body)

    q = lambda v: " --q %s" % v
    body = "".join(cell("S1", 10, q(v), "_q%s_kfix" % v) for v in ("0.0", "0.25", "0.5", "0.75")) + "".join(cell("S1r1", 10, q(v), "_q%s" % v) for v in ("0.25", "0.5")) + JOIN
    body += decomp("S1_M2_q0.0_kfix", "S1", OUT, 60, background=False)
    w("cpu_t20_c1", "P1-c (kappa fixed 1.6032): S1 q = 0 / 0.25 / 0.5 / 0.75 and s1 q = 0.25 / 0.5 (6 cells x 10 workers); then P1-d of S1 q = 0 (60 workers).", ["S1", "S1r1"], body)

    body = cell("S1r1", 10, q("0.75"), "_q0.75") + "".join(cell("S1r2", 10, q(v), "_q%s" % v) for v in ("0.25", "0.5", "0.75")) + "".join(cell("S1r3", 10, q(v), "_q%s" % v) for v in ("0.25", "0.5")) + JOIN
    w("cpu_t20_c2", "P1-c (kappa fixed 1.6032): s1 q = 0.75, s2 q = 0.25 / 0.5 / 0.75, s3 q = 0.25 / 0.5 (6 cells x 10 workers).", ["S1r1", "S1r2", "S1r3"], body)

    dk = " --kdelta 0.0 --q 0.0"
    body = cell("S1r3", 12, q("0.75"), "_q0.75") + cell("S1", 12, dk, "_q0.0_dk0.0_kfix") + "".join(cell("S1r%d" % r, 12, dk, "_q0.0_dk0.0") for r in (1, 2, 3)) + JOIN
    body += "".join(near("S1r%dt01" % r, 20) for r in (1, 2, 3)) + JOIN
    w("cpu_t20_c3", "P1-c s3 q = 0.75 and P2-a (Delta kappa = 0, q = 0, kappa fixed 1.6032) on S1 / s1-s3 (5 cells x 12 workers); then P1-b near-optimal-s scans of S1r1-3t01 (theta_d 0.1).", ["S1", "S1r1", "S1r2", "S1r3"], body)

    body = cell("S1", 15, " --kdelta 0.0 --q 1.0", "_q1.0_dk0.0_kfix") + "".join(cell("S1r%d" % r, 15, " --kdelta 0.0 --q 1.0", "_q1.0_dk0.0") for r in (1, 2, 3)) + JOIN
    w("cpu_t20_c4", "P2-a supplement: Delta kappa = 0, q = 1 with kappa fixed 1.6032 on S1 / s1-s3 (4 cells x 15 workers), completes the 2 x 2 table of exit friction and inertia.", ["S1", "S1r1", "S1r2", "S1r3"], body)

    body = "".join(decomp("%s_M2" % s, s, SRC, 8) for s in ("S1", "S1r1", "S1r2", "S1r3")) + "".join(decomp("S1r%d_M2_q0.0" % r, "S1r%d" % r, SRC, 8) for r in (1, 2, 3)) + JOIN
    w("cpu_t20_d", "P1-d: price / share decomposition (B, C) of the benchmark cells on 4 instances and of the q = 0 cells on s1-s3; A and D are read from the source cells (7 cells x 8 workers).", ["S1", "S1r1", "S1r2", "S1r3"], body)

    make_c05 = "python tools/r20_nyc.py scenario > $RLP_ROOT/logs/nyc30_sb_c05_scenario.log 2>&1 || exit 1   # deterministic copy of nyc30_sb with vp.npy rescaled\n"
    body, thd_only = make_c05, None
    for key, tag, extra in (("thd", "_thd", " --override beta_driver=%s" % k["thd"]["theta_d"]), ("c05", "_c05", " --scenario_dir ../scenarios/nyc30_sb_c05")):
        ov = extra + " --override driver_kappa_mean=%.6f" % k[key]["kmean_B"]
        body += fg("python tools/r10_proto.py --nyc sb30 --tag %s%s --out %s --cache %s/sb30%s_cache.json --workers 60" % (tag, ov, NYC_OUT, NYC_OUT, tag), "sb30_M2%s" % tag)
        body += fg("python tools/r14_u1.py near --nyc sb30 --tag %s%s --out %s --workers 60" % (tag, ov, NYC_OUT), "sb30_M2%s_near" % tag)
        if key == "thd":
            thd_only = body[len(make_c05):]
    w("cpu_t20_nyc_thd", "BATCH 2, fallback only (if both cells exceed the remaining budget): the theta_d x 0.5 cell of cpu_t20_nyc alone.", [], thd_only)
    w("cpu_t20_nyc", "P2-b: nyc30_sb x M2 static search protocol v2 (as R17) with theta_d x 0.5 and with reservation dispersion x 0.5 (kappa re-calibrated, %s); about 1.1 h per cell on 60 cores." % Path(a.kappa_json).name, [], body)
    print("wrote 8 jsub scripts")


if __name__ == "__main__":
    main()
