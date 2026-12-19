#!/usr/bin/env python
"""Round 18 (NYC wrap-up diagnostics): manifests and jsub scripts.  python platform/make_plans_r18.py   (nothing here talks to the platform)
Task A (gpu_old, one card per group, nyc30_sb, seed 1, 30 epochs, P0 then P1S3; validation at epochs 0,2,4,..,10 then every 5; checkpoint every epoch):
  gpu_t18_d0  prefix d18a   D0: only the epoch-0 validation (--validate_at_start) and the denser early validation
  gpu_t18_d1  prefix d18b   D1: D0 + exploration noise x 0.25 (--explore_noise_scale 0.25)
  gpu_t18_d2  prefix d18c   D2: D1 + actor learning rate x 0.3 (-alr 3e-06; default 1e-05)
Task B (common, 60 cores): cpu_t18_floor   static sensitivity to a platform-share floor on nyc30_sb (tools/r18_floor.py)."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "platform"
HEAD = "#!/bin/bash\n#JSUB -J {name}\n#JSUB -q {q}\n#JSUB -n {n}\n{gpu}#JSUB -o {name}.%J.out\n#JSUB -e {name}.%J.err\n"
PRE = 'export RLP_ROOT="$HOME/rlp"   # batch environment may not inherit it; must come before the first use\nsource "$RLP_ROOT/RL_pricing_modified/platform/jsub/_common.sh"\n'
EARLY = "--validate_at_start --val_early_every 2 --val_early_until 10"
GROUPS = [("d0", "d18a", EARLY, "D0: epoch-0 validation + validation every 2 epochs up to epoch 10"),
          ("d1", "d18b", EARLY + " --explore_noise_scale 0.25", "D1: D0 + exploration noise x 0.25"),
          ("d2", "d18c", EARLY + " --explore_noise_scale 0.25 -alr 0.000003", "D2: D1 + actor learning rate x 0.3 (3e-6)")]


def write(path, text):
    Path(path).write_text(text); os.chmod(path, 0o644)


def main():
    for g, pfx, extra, comment in GROUPS:
        write(P / "manifests" / ("t18_%s.txt" % g), "t3 N30 M2 P0 1\nt3 N30 M2 P1S3 1\n")
        env = "export T2_PFX=%s T2_R10=1 T2_R10_START=r10/proto2_nyc T2_EPOCHS=30 T2_VAL_DAYS=8 T2_VAL_EVERY=5 T2_CKPT_EVERY=1 T2_EXTRA=\"%s\" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2\n" % (pfx, extra)
        body = env + "hostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv | head -3; free -g | head -2\npython platform/check_env.py || true\npython platform/job_packer.py --manifest platform/manifests/t18_%s.txt --device cuda\n" % g
        write(P / "jsub" / ("gpu_t18_%s.jsub" % g), HEAD.format(name="gpu_t18_" + g, q="gpu_old", n=8, gpu="#JSUB -gpgpu 1\n")
              + "# nyc30_sb seed 1, 30 epochs, P0 then P1S3 on one card.  %s.  Warm start = sb30_M2_start_{P0,P1}.json of round 17 (artifacts/v2_runs/r10/proto2_nyc).  Re-submitting resumes from the newest checkpoint.\n" % comment + PRE + body)
    out = "../artifacts/v2_runs/r18"
    body = "export OMP_NUM_THREADS=1\nmkdir -p %s\npython platform/check_env.py || true\nfree -g | head -2\npython tools/r18_floor.py --nyc sb30 --floors 0.30,0.50 --offsets 0,0.025,0.05 --out %s --cache %s/sb30_floor_cache.json --workers 60\n" % (out, out, out)
    write(P / "jsub" / "cpu_t18_floor.jsub", HEAD.format(name="cpu_t18_floor", q="common", n=60, gpu="")
          + "# Round 18 task B: nyc30_sb, share fixed at 0.30/0.325/0.35/0.50/0.525/0.55, constant and four-period price search (protocol v2).  Re-submitting resumes from the cache file.\n" + PRE + body)
    print("wrote 3 gpu jsub + manifests, 1 cpu jsub")


if __name__ == "__main__":
    main()
