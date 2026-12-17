#!/usr/bin/env python
"""Round 14 (single-factor supplements and anti-chance checks): manifests, jsub scripts.  python platform/make_plans_r14.py   (nothing here talks to the platform)
Batch 1 (all independent, can run together): cpu_t14_f2 (F2 theta_d x3 + F4 f24, then U1 near-optimal shares), cpu_t14_f4 (F4 f48 + U1 near for S1/S2/S3),
  cpu_t14_u2_r{1,2,3} (U2: 6 cells per instance), cpu_t14_u3a (U3 group 1: S1 x M2 P1.5SC from the constant solution, 5 seeds).
Batch 2 (needs S1r1_M2_start_*.json from cpu_t14_u2_r1): cpu_t14_u3b (U3 group 2: instance supply_binding_s1, P0 / P1S3 / P1.5S x seeds 1-3, 9 runs).
Static cells use tools/r10_proto.py (protocol v2); M0 / T3c cells use the price cap 5.0 (tag _pmax5; round-13 decision), M2 / M3 cells are insensitive to the cap."""
from pathlib import Path
P = Path(__file__).resolve().parent
HEAD = "#!/bin/bash\n#JSUB -J {name}\n#JSUB -q common\n#JSUB -n {n}\n#JSUB -o {name}.%J.out\n#JSUB -e {name}.%J.err\n"
PRE = ('export RLP_ROOT="$HOME/rlp"   # batch environment may not inherit it; must come before the first use\nsource "$RLP_ROOT/RL_pricing_modified/platform/jsub/_common.sh"\nexport OMP_NUM_THREADS=1\n'
       'mkdir -p ../artifacts/v2_runs/r10/proto2 $RLP_ROOT/logs\npython platform/check_env.py || true\npython platform/check_scenarios.py {settings} || exit 1   # fail now, not after 2 h\n')
OUT = "../artifacts/v2_runs/r10/proto2"


def w(name, comment, settings, body, n=60):
    (P / "jsub" / (name + ".jsub")).write_text(HEAD.format(name=name, n=n) + "# " + comment + "\n" + PRE.format(settings=" ".join(settings)) + body)


def cell(st, mk, workers, extra="", tag=""):
    return "python tools/r10_proto.py --setting %s --market %s --out %s --workers %d%s%s > $RLP_ROOT/logs/%s_%s%s.log 2>&1 &\n" % (st, mk, OUT, workers, (" --tag " + tag) if tag else "", extra, st, mk, tag)


def near(st, mk, workers):
    return "python tools/r14_u1.py near --setting %s --market %s --workers %d --out %s > $RLP_ROOT/logs/%s_%s_near.log 2>&1\n" % (st, mk, workers, OUT, st, mk)


def packer_job(name, manifest, lo, hi, n, comment, settings):
    body = ("export T2_R10_START=r10/proto2 T2_PFX=t14 T2_VAL_DAYS=8 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5\npids=()\nfor ((k = %d; k < %d; k++)); do\n"
            "  python platform/job_packer.py --manifest platform/manifests/%s --start $k --end $((k+1)) --device cpu &\n  pids+=($!)\ndone\n"
            "trap 'kill -TERM \"${pids[@]}\" 2>/dev/null' TERM\njob_rc=0\nfor p in \"${pids[@]}\"; do\n  wait \"$p\"; r=$?\n  while [ \"$r\" -gt 128 ] && kill -0 \"$p\" 2>/dev/null; do wait \"$p\"; r=$?; done\n  [ \"$r\" -gt \"$job_rc\" ] && job_rc=$r\ndone\nexit $job_rc\n") % (lo, hi, manifest)
    w(name, comment, settings, body, n)


def main():
    cap = " --pmax 5"; ct = "_pmax5"
    w("cpu_t14_f2", "F2 (theta_d 0.5 / 0.3 / 0.1 on the benchmark instance, kappa re-calibrated to target B in configs/driver_model_v2e_w025_bdB_f2.json) + F4 f24 (24 vehicles): protocol-v2 static cells, 15 workers each; then U1 near-optimal share scans.",
      ["S1t05", "S1t03", "S1t01", "S1f24"],
      "".join(cell(s, "M2", 15) for s in ("S1t05", "S1t03", "S1t01", "S1f24")) + "wait\n" + "".join(near(s, "M2", 60) for s in ("S1t05", "S1t03", "S1t01", "S1f24")))
    w("cpu_t14_f4", "F4 f48 (48 vehicles, kappa unchanged) static cell (30 workers) + U1 near-optimal share scans of the existing S1 / S2 / S3 x M2 cells (10 workers each), then f48.",
      ["S1f48", "S1", "S2", "S3"],
      cell("S1f48", "M2", 30) + "".join(near(s, "M2", 10).replace("\n", " &\n") for s in ("S1", "S2", "S3")) + "wait\n" + near("S1f48", "M2", 60))
    for r in (1, 2, 3):
        s, t = "S1r%d" % r, "S1r%dt01" % r
        w("cpu_t14_u2_r%d" % r, "U2 instance supply_binding_s%d (same generator parameters as the benchmark, seed %d; all model parameters as the benchmark, no re-calibration): 6 protocol-v2 cells, 10 workers each: M2, M2 q = 0, M0 / T3c (cap 5.0), M3, M2 with theta_d 0.1." % (r, r),
          [s, t],
          cell(s, "M2", 10) + cell(s, "M2", 10, " --q 0.0", "_q0.0") + cell(s, "M0", 10, cap, ct) + cell(s, "T3c", 10, cap, ct) + cell(s, "M3", 10) + cell(t, "M2", 10) + "wait\n")
    (P / "manifests" / "t14_u3a.txt").write_text("".join("t3 S1 M2 P1.5SC %d\n" % k for k in range(1, 6)))
    (P / "manifests" / "t14_u3b.txt").write_text("".join("t3 S1r1 M2 %s %d\n" % (p, k) for p in ("P0", "P1S3", "P1.5S") for k in (1, 2, 3)))
    packer_job("cpu_t14_u3a", "t14_u3a.txt", 0, 5, 30, "U3 group 1 (independence): S1 x M2, P1.5S stabilised, warm start from the CONSTANT static solution S1_M2_start_P1.json, 5 seeds, validation 8 days; 5 runs x 5 threads.", ["S1"])
    packer_job("cpu_t14_u3b", "t14_u3b.txt", 0, 9, 45, "U3 group 2 (second instance): supply_binding_s1, P0 / P1S3 / P1.5S x seeds 1-3 (9 runs x 5 threads), warm start from S1r1_M2_start_*.json (needs cpu_t14_u2_r1).", ["S1r1"])
    print("wrote 7 jsub scripts (6 in batch 1, cpu_t14_u3b in batch 2), 2 manifests")


if __name__ == "__main__":
    main()
