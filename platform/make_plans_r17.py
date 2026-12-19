#!/usr/bin/env python
"""Round 17 (NYC step 1): manifests, plan file and jsub scripts.  python platform/make_plans_r17.py   (nothing here talks to the platform; run tools/r17_gate_start.py first)
Batch A (common, 60 cores each): cpu_t17_static_sb242 / _sb30 / _orig   protocol-v2 static searches on nyc242_sb, nyc30_sb (M2, before_dispatch, q = 1) and the original NYC-242 (price only, s = 0.75)
                                  -> artifacts/v2_runs/r10/proto2_nyc/  (the same commands as the round-11 jobs cpu_t11_static_*; orig30 is not needed this round)
Batch B (gpu_old, 1 card):        gpu_t17_gate   12-epoch resource gate: nyc30_sb P0 and P1S3, nyc242_sb P1S3 (plan t17_gate.json, prefix g17, resource only)
Batch C (gpu_old, 3 cards):       gpu_t17_c_s1..s3   nyc30_sb RL, price only (P0, s = 0.75) vs price + one city-wide share (P1S3), seeds 1-3, 100 epochs; card k runs P0 seed k then P1S3 seed k.
                                  Submitted only after cpu_t17_static_sb30 and gpu_t17_gate have finished and passed."""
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
    out = "../artifacts/v2_runs/r10/proto2_nyc"
    stat = lambda w, nw: "python tools/r10_proto.py --nyc {w} --out {o} --cache {o}/{w}_cache.json --workers {nw}".format(w=w, o=out, nw=nw)
    env = "export OMP_NUM_THREADS=1\nmkdir -p %s\npython platform/check_env.py || true\nfree -g | head -2\n" % out
    near = lambda w: "python tools/r14_u1.py near --nyc {w} --out {o} --workers 60\n".format(w=w, o=out)   # U1: near-optimal range of the constant share, (p*, s* +- 0.1 step 0.025) on the 10 test days
    cpu("cpu_t17_static_sb242", 60, env + stat("sb", 60) + "\n" + near("sb"), "Static search protocol v2 on nyc242_sb (cell sb_M2): about 357 core-h, 6-7.5 h on 60 cores, then the near-optimal-s scan (90 test-day runs, about 5 min).  Re-submitting the same script resumes from the cache file.")
    cpu("cpu_t17_static_sb30", 60, env + stat("sb30", 60) + "\n" + near("sb30"), "Static search protocol v2 on nyc30_sb (cell sb30_M2): about 95 core-h, 1.6-2 h on 60 cores, then the near-optimal-s scan (90 runs, about 2 min).  Re-submitting resumes from the cache file.")
    cpu("cpu_t17_static_orig", 60, env + stat("orig", 60) + "\n", "Original NYC-242, price only (s = 0.75; cell orig_M0: constant price + four-period price): about 41 core-h, about 0.7 h on 60 cores.")
    # ---- B: gate (12 epochs, plan file, prefix g17, resource only: starts from tools/r17_gate_start.py)
    os.environ.update(T2_R10="1", T2_PFX="g17", T2_R10_START="r17/gate_start", T2_DEVICE="cuda", T2_VAL_EVERY="12", T2_CKPT_EVERY="6", T2_VAL_DAYS="8")
    os.environ.pop("T2_REPLAY_EPOCHS", None)
    sys.path.insert(0, str(ROOT / "tools"))
    import t2_run as R
    jobs = []
    for st, mk, pol in (("N30", "M2", "P0"), ("N30", "M2", "P1S3"), ("N242", "M2", "P1S3")):
        name, args = R.build(SimpleNamespace(setting=st, policy=pol, start="warm", seed=1, epochs=12, passenger_model="M2", w=0.25, t3=True, market=mk))
        args = [a.replace(str(R.WORK) + "/", "../") for a in args]   # portable: relative to RL_pricing_modified on the platform
        jobs.append({"name": "gate_%s_%s_%s" % (st, mk, pol), "args": args})
    write(P / "plans" / "t17_gate.json", json.dumps({"defaults": [], "jobs": jobs}, indent=1))
    reg = "--registry \"$RLP_ROOT/artifacts/v2_runs/registry.jsonl\""
    gb = "export T2_R10_START=r17/gate_start OMP_NUM_THREADS=2 MKL_NUM_THREADS=2\nhostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv | head -3; free -g | head -2\npython platform/check_env.py || true\n"
    gpu("gpu_t17_gate", gb + "for j in gate_N30_M2_P0 gate_N30_M2_P1S3 gate_N242_M2_P1S3; do python tools/batch_run.py platform/plans/t17_gate.json --job $j " + reg + "; done\ntail -n 4 \"$RLP_ROOT/artifacts/v2_runs/registry.jsonl\"\n",
        "Gate (resource only, constant warm starts from artifacts/v2_runs/r17/gate_start): nyc30_sb P0, nyc30_sb P1S3, nyc242_sb P1S3, 12 epochs each, one validation (8 days) at epoch 12.")
    # ---- C: nyc30_sb RL, three cards (card k: P0 seed k, then P1S3 seed k)
    man = P / "manifests"
    common = "export T2_PFX=t17 T2_R10_START=r10/proto2_nyc T2_VAL_DAYS=8 T2_VAL_EVERY=10 T2_CKPT_EVERY=5 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2\nhostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv | head -3; free -g | head -2\npython platform/check_env.py || true\n"
    for k in (1, 2, 3):
        write(man / ("t17_c_s%d.txt" % k), "t3 N30 M2 P0 %d\nt3 N30 M2 P1S3 %d\n" % (k, k))
        gpu("gpu_t17_c_s%d" % k, common + "python platform/job_packer.py --manifest platform/manifests/t17_c_s%d.txt --device cuda\n" % k,
            "nyc30_sb RL seed %d: P0 (price only, s = 0.75) then P1S3 (price + one city-wide share), 100 epochs each, one after the other on ONE card (re-submitting resumes from the newest checkpoint).  "
            "Needs artifacts/v2_runs/r10/proto2_nyc/sb30_M2_start_{P0,P1}.json from cpu_t17_static_sb30." % k)
    print("wrote 3 static + 1 gate + 3 RL jsub scripts, plan t17_gate.json, 3 manifests")


if __name__ == "__main__":
    main()
