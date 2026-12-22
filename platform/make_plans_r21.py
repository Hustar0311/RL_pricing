#!/usr/bin/env python
"""Round 21 ((b) re-search of the q = 0 and 2 x 2 cells): jsub scripts.  python platform/make_plans_r21.py   (nothing here talks to the platform)
  cpu_t21_q0   Q0 (Delta kappa 3.7, q = 0; re-search only, B / C exist from round 20) and K0Q0 (Delta kappa 0, q = 0; B / C search, then re-search), 4 instances each
  cpu_t21_q1   Q1 (benchmark, q = 1) and K0Q1, the same way (plan A only)
Inputs are uploaded to artifacts/v2_runs/r21/src (source cells) and r21/src_decomp (round-20 decompositions); outputs to r21/proto2 and r21/decomp."""
from pathlib import Path

P = Path(__file__).resolve().parent
SRC, SDEC = "../artifacts/v2_runs/r21/src", "../artifacts/v2_runs/r21/src_decomp"
OUT, DEC = "../artifacts/v2_runs/r21/proto2", "../artifacts/v2_runs/r21/decomp"
INST = ["S1", "S1r1", "S1r2", "S1r3"]
GROUPS = {   # group -> (cell names of the 4 instances, B / C already searched in round 20)
    "Q0": (["S1_M2_q0.0_kfix"] + ["S1r%d_M2_q0.0" % r for r in (1, 2, 3)], True),
    "K0Q0": (["S1_M2_q0.0_dk0.0_kfix"] + ["S1r%d_M2_q0.0_dk0.0" % r for r in (1, 2, 3)], False),
    "Q1": (["%s_M2" % s for s in INST], True),
    "K0Q1": (["S1_M2_q1.0_dk0.0_kfix"] + ["S1r%d_M2_q1.0_dk0.0" % r for r in (1, 2, 3)], False),
}
HEAD = "#!/bin/bash\n#JSUB -J {name}\n#JSUB -q common\n#JSUB -n 60\n#JSUB -o {name}.%J.out\n#JSUB -e {name}.%J.err\n"
PRE = ('export RLP_ROOT="$HOME/rlp"   # batch environment may not inherit it; must come before the first use\nsource "$RLP_ROOT/RL_pricing_modified/platform/jsub/_common.sh"\nexport OMP_NUM_THREADS=1\n'
       "mkdir -p %s %s $RLP_ROOT/logs\npython platform/check_env.py || true\npython platform/check_scenarios.py %s || exit 1   # fail now, not after an hour\n" % (OUT, DEC, " ".join(INST)))


def rsb(cell, st, dec_dir, workers):
    return "python tools/r21_rsb.py --cell %s --setting %s --src %s --decomp %s/%s_decomp.json --out %s --workers %d > $RLP_ROOT/logs/%s_rs.log 2>&1" % (cell, st, SRC, dec_dir, cell, OUT, workers, cell)


def job(name, comment, groups):
    body = "rc=0; pids=()\n"
    for g in groups:
        cells, have = GROUPS[g]
        for cell, st in zip(cells, INST):
            if have:
                body += rsb(cell, st, SDEC, 5) + " &\npids+=($!)\n"
            else:   # B / C first, then the re-search, in one chain
                body += "( python tools/r20_decomp.py --cell %s --setting %s --src %s --out %s --workers 10 > $RLP_ROOT/logs/%s_decomp.log 2>&1 \\\n  && %s ) &\npids+=($!)\n" % (cell, st, SRC, DEC, cell, rsb(cell, st, DEC, 10))
    body += 'for p in "${pids[@]}"; do wait "$p" || rc=1; done\necho "job exit $rc"; exit $rc\n'
    (P / "jsub" / (name + ".jsub")).write_text(HEAD.format(name=name) + "# " + comment + "\n" + PRE + body)


def main():
    job("cpu_t21_q0", "Round 21 plans A and B: (b) re-search of Q0 (4 cells x 5 workers) and B / C search + (b) re-search of K0Q0 (4 chains x 10 workers).", ["Q0", "K0Q0"])
    job("cpu_t21_q1", "Round 21 plan A only: (b) re-search of Q1 (4 cells x 5 workers) and B / C search + (b) re-search of K0Q1 (4 chains x 10 workers).", ["Q1", "K0Q1"])
    print("wrote 2 jsub scripts")


if __name__ == "__main__":
    main()
