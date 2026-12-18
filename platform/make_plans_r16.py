#!/usr/bin/env python
"""Round 16 (clock-input variant, small scenario): manifest and jsub script.  python platform/make_plans_r16.py   (nothing here talks to the platform)
A  cpu_t16_a   S1 x M2, P1.5S stabilised from the CONSTANT solution S1_M2_start_P1.json, share-row actor lr x 0.3, with a fixed day-clock input
               (--clock_encoding sincos / onehot4 instead of the learned per-minute embedding); 3 seeds each = 6 runs x 5 threads, prefix t16_, validation 8 days.
               Control = round-15 P1.5SClr03 (legacy clock), already retrieved."""
from pathlib import Path
P = Path(__file__).resolve().parent
HEAD = "#!/bin/bash\n#JSUB -J {name}\n#JSUB -q common\n#JSUB -n {n}\n#JSUB -o {name}.%J.out\n#JSUB -e {name}.%J.err\n"
PRE = ('export RLP_ROOT="$HOME/rlp"   # batch environment may not inherit it; must come before the first use\nsource "$RLP_ROOT/RL_pricing_modified/platform/jsub/_common.sh"\nexport OMP_NUM_THREADS=1\n'
       'mkdir -p ../artifacts/v2_runs/r10/proto2 $RLP_ROOT/logs\npython platform/check_env.py || true\npython platform/check_scenarios.py {settings} || exit 1\n')


def main():
    (P / "manifests" / "t16_a.txt").write_text("".join("t3 S1 M2 %s %d\n" % (pol, k) for pol in ("P1.5SC_sincos", "P1.5SC_onehot4") for k in (1, 2, 3)))
    body = ("export T2_R10_START=r10/proto2 T2_PFX=t16 T2_VAL_DAYS=8 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5\npids=()\nfor ((k = 0; k < 6; k++)); do\n"
            "  python platform/job_packer.py --manifest platform/manifests/t16_a.txt --start $k --end $((k+1)) --device cpu &\n  pids+=($!)\ndone\n"
            "trap 'kill -TERM \"${pids[@]}\" 2>/dev/null' TERM\njob_rc=0\nfor p in \"${pids[@]}\"; do\n  wait \"$p\"; r=$?\n  while [ \"$r\" -gt 128 ] && kill -0 \"$p\" 2>/dev/null; do wait \"$p\"; r=$?; done\n"
            "  [ \"$r\" -gt \"$job_rc\" ] && job_rc=$r\ndone\nexit $job_rc\n")
    name = "cpu_t16_a"
    (P / "jsub" / (name + ".jsub")).write_text(HEAD.format(name=name, n=30) + "# S1 x M2, P1.5S stabilised from the constant solution, share-row lr x0.3, fixed clock input sincos / onehot4, seeds 1-3 each, validation 8 days, 6 runs x 5 threads (control: t15 P1.5SClr03, legacy clock).\n"
                                               + PRE.format(settings="S1") + body)
    print("wrote platform/jsub/cpu_t16_a.jsub, manifests/t16_a.txt")


if __name__ == "__main__":
    main()
