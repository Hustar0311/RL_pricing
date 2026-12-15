#!/usr/bin/env python
"""Round 11: writes the platform manifests, plan files and jsub scripts of the unified batch (run locally; commit the result).  python platform/make_plans_r11.py
Nothing here talks to the platform.  Layout on the platform: $RLP_ROOT/{RL_pricing_modified,artifacts,scenarios,RL_pricing_baseline}.

 A  static searches (queue common, 60 cores):  cpu_t11_static_sb242 / _sb30 / _orig       -> artifacts/v2_runs/r10/proto2_nyc/
 B  grid training, 130 runs (common, 60 cores, 12 packers x 5 threads):  cpu_t11_grid_00 .. _10   manifest t11_grid.txt (S1xM2 25 + T3-rest 105)
 C  NYC gates, 12 epochs (gpu_old):  gpu_t11_gate_o242, gpu_t11_gate_sb  (plan t11_gate.json)
 D  NYC T9 (gpu_old, one card each): gpu_t11_t9_n242_s1..s3 (3 runs each), gpu_t11_t9_n30 (4 seeds x 3 policies)
 E  NYC T8 original, price only (gpu_old): gpu_t11_t8_s1..s3 (1 run each)"""
import json, os, sys
from pathlib import Path
from types import SimpleNamespace
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "platform"
HEAD = "#!/bin/bash\n#JSUB -J {name}\n#JSUB -q {q}\n#JSUB -n {n}\n{gpu}#JSUB -o {name}.%J.out\n#JSUB -e {name}.%J.err\n"
PRE = 'export RLP_ROOT="$HOME/rlp"   # batch environment may not inherit it; must come before the first use\nsource "$RLP_ROOT/RL_pricing_modified/platform/jsub/_common.sh"\n'


def write(path, text):
    Path(path).write_text(text); os.chmod(path, 0o644)


def cpu(name, n, body, comment):
    write(P / "jsub" / (name + ".jsub"), HEAD.format(name=name, q="common", n=n, gpu="") + "# " + comment + "\n" + PRE + body)


def gpu(name, body, comment):
    write(P / "jsub" / (name + ".jsub"), HEAD.format(name=name, q="gpu_old", n=8, gpu="#JSUB -gpgpu 1\n") + "# " + comment + "\n" + PRE + body)


def main():
    # ---- A: static searches
    out = "../artifacts/v2_runs/r10/proto2_nyc"
    stat = lambda w, nw: "python tools/r10_proto.py --nyc {w} --out {o} --cache {o}/{w}_cache.json --workers {nw}".format(w=w, o=out, nw=nw)
    env = "export OMP_NUM_THREADS=1\nmkdir -p %s\npython platform/check_env.py || true\nfree -g | head -2\n" % out
    cpu("cpu_t11_static_sb242", 60, env + stat("sb", 60) + "\n", "Static search protocol v2 on nyc242_sb (cell sb_M2): about 357 core-h, about 6-7 h on 60 cores.  Re-submitting the same script resumes from the cache file.")
    cpu("cpu_t11_static_sb30", 60, env + stat("sb30", 60) + "\n", "Static search protocol v2 on nyc30_sb (cell sb30_M2): about 95 core-h, about 2 h on 60 cores.")
    cpu("cpu_t11_static_orig", 60, env + stat("orig", 40) + " &\n" + stat("orig30", 20) + " &\nwait\n", "Original NYC-242 / NYC-30, price-only (P0) references (cells orig_M0, orig30_M0): about 50 core-h, about 1 h on 60 cores.")
    # ---- B: grid batch, 130 runs
    man = P / "manifests"
    lines = (man / "t10_s1m2.txt").read_text().split("\n") + (man / "t10_rest.txt").read_text().split("\n")
    lines = [l for l in lines if l.strip()]
    assert len(lines) == 130, len(lines)
    write(man / "t11_grid.txt", "\n".join(lines) + "\n")
    per = 12
    njobs = (len(lines) + per - 1) // per
    for k in range(njobs):
        s, e = k * per, min((k + 1) * per, len(lines))
        body = ("export T2_R10_START=r10/proto2 T2_PFX=t11 T2_VAL_DAYS=8 OMP_NUM_THREADS=5 MKL_NUM_THREADS=5\npython platform/check_env.py || true\npids=()\nfor ((k = %d; k < %d; k++)); do\n"
                "  python platform/job_packer.py --manifest platform/manifests/t11_grid.txt --start $k --end $((k+1)) --device cpu &\n  pids+=($!)\ndone\n"
                "trap 'kill -TERM \"${pids[@]}\" 2>/dev/null' TERM\njob_rc=0\nfor p in \"${pids[@]}\"; do\n  wait \"$p\"; r=$?\n  while [ \"$r\" -gt 128 ] && kill -0 \"$p\" 2>/dev/null; do wait \"$p\"; r=$?; done\n  [ \"$r\" -gt \"$job_rc\" ] && job_rc=$r\ndone\nexit $job_rc\n") % (s, e)
        cpu("cpu_t11_grid_%02d" % k, 60, body, "Grid batch job %d of %d: lines %d..%d of t11_grid.txt (%d runs, 1 per packer, 5 threads each, 60 cores).  Warm starts r10/proto2, 8 validation days (seeds 301-308), 20 CRN test days." % (k, njobs, s, e - 1, e - s))
    # ---- NYC runs: names t11_<setting>_<market>_<policy>_seed<k>
    cards = {}
    for k in (1, 2, 3):
        cards["t9_n242_s%d" % k] = ["t3 N242 M2 %s %d" % (p, k) for p in ("P1.5S", "P2S", "P2KS")]
    cards["t9_n30"] = ["t3 N30 M2 %s %d" % (p, k) for k in (1, 2, 3, 4) for p in ("P1.5S", "P2S", "P2KS")]
    for k in (1, 2, 3):
        cards["t8_s%d" % k] = ["t3 O242 M0 P0 %d" % k]
    common = "export T2_PFX=t11 T2_R10_START=r10/proto2_nyc T2_VAL_DAYS=8 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2\nhostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv | head -3; free -g | head -2\npython platform/check_env.py || true\n"
    for name, ls in cards.items():
        write(man / ("t11_%s.txt" % name), "\n".join(ls) + "\n")
        extra = {"t9_n242": "export T2_VAL_EVERY=20\n", "t9_n30": "export T2_VAL_EVERY=10\n", "t8": "export T2_VAL_EVERY=20 T2_REPLAY_EPOCHS=4\n"}
        ex = next(v for k_, v in extra.items() if name.startswith(k_))
        body = common + ex + "python platform/job_packer.py --manifest platform/manifests/t11_%s.txt --device cuda\n" % name
        gpu("gpu_t11_" + name, body, "NYC %s: %d run(s) one after another on ONE card (job_packer; re-submitting the same script resumes from the newest checkpoint).  Needs artifacts/v2_runs/r10/proto2_nyc/*_start_*.json from the static jobs." % (name, len(ls)))
    # ---- C: gates (12 epochs, plan file, PFX g11)
    os.environ.update(T2_R10="1", T2_PFX="g11", T2_R10_START="r10/proto2_nyc", T2_DEVICE="cuda", T2_VAL_EVERY="12", T2_CKPT_EVERY="6", T2_VAL_DAYS="8")
    sys.path.insert(0, str(ROOT / "tools"))
    import t2_run as R
    jobs = []
    for st, mk, pol, rep in (("O242", "M0", "P0", "4"), ("N242", "M2", "P2KS", ""), ("N30", "M2", "P2KS", "")):
        os.environ["T2_REPLAY_EPOCHS"] = rep
        if not rep:
            os.environ.pop("T2_REPLAY_EPOCHS")
        name, args = R.build(SimpleNamespace(setting=st, policy=pol, start="warm", seed=1, epochs=12, passenger_model="M2", w=0.25, t3=True, market=mk))
        args = [a.replace(str(R.WORK) + "/", "../") for a in args]   # portable: relative to RL_pricing_modified on the platform
        jobs.append({"name": "gate_%s_%s_%s" % (st, mk, pol), "args": args})
    write(P / "plans" / "t11_gate.json", json.dumps({"defaults": [], "jobs": jobs}, indent=1))
    reg = "--registry \"$RLP_ROOT/artifacts/v2_runs/registry.jsonl\""
    gb = "export T2_R10_START=r10/proto2_nyc OMP_NUM_THREADS=2 MKL_NUM_THREADS=2\nhostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv | head -3; free -g | head -2\npython platform/check_env.py || true\n"
    gpu("gpu_t11_gate_o242", gb + "python tools/batch_run.py platform/plans/t11_gate.json --job gate_O242_M0_P0 " + reg + "\ntail -n 3 \"$RLP_ROOT/artifacts/v2_runs/registry.jsonl\"\n",
        "Gate: NYC-242 original P0, 12 epochs, replay capacity 4 epochs, one validation (8 seeds) at epoch 12.  Measures the steady-state epoch time, RSS, checkpoint size and validation cost.")
    gpu("gpu_t11_gate_sb", gb + "for j in gate_N242_M2_P2KS gate_N30_M2_P2KS; do python tools/batch_run.py platform/plans/t11_gate.json --job $j " + reg + "; done\ntail -n 4 \"$RLP_ROOT/artifacts/v2_runs/registry.jsonl\"\n",
        "Gate: nyc242_sb P2KS (replay 10 epochs) then nyc30_sb P2KS, 12 epochs each, one validation (8 seeds) at epoch 12.")
    print("manifests/plans/jsub written:", njobs, "grid jobs;", len(cards), "NYC card jobs;", len(jobs), "gate runs")


if __name__ == "__main__":
    main()
