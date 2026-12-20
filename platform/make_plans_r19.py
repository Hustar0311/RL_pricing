#!/usr/bin/env python
"""Round 19 (nyc242_sb: can RL hold the static solution?): manifests and jsub scripts.  python platform/make_plans_r19.py   (nothing here talks to the platform)
D2 setting of round 18 on nyc242_sb, seed 1, 30 epochs, one gpu_old card per policy (two jobs in parallel):
  gpu_t19_p0  prefix d19a  P0   warm start sb_M2_start_P0.json (static four-period prices, s = 0.75)
  gpu_t19_p1  prefix d19b  P1S3 warm start sb_M2_start_P1.json (static constant (1.150, 0.150))
Validation (8 days, whole 2880-minute horizon) at epochs 0,5,..,30; checkpoint every 5 epochs, light (no replay: --checkpoint_light), latest 2 + best kept (--keep_checkpoints 2).
After training: post_run (CRN of the validation-selected epoch + policy_best.pt) and the CRN test of epoch 30 (main criterion)."""
import os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "platform"
HEAD = "#!/bin/bash\n#JSUB -J {name}\n#JSUB -q gpu_old\n#JSUB -n 8\n#JSUB -gpgpu 1\n#JSUB -o {name}.%J.out\n#JSUB -e {name}.%J.err\n"
PRE = 'export RLP_ROOT="$HOME/rlp"   # batch environment may not inherit it; must come before the first use\nsource "$RLP_ROOT/RL_pricing_modified/platform/jsub/_common.sh"\n'
EXTRA = "--validate_at_start --explore_noise_scale 0.25 -alr 0.000003 --checkpoint_light"
RUNS = [("p0", "d19a", "P0", ""), ("p1", "d19b", "P1S3", ""), ("p1k", "d19c", "P1S3", "0.00009")]   # d19c: kappa_lr 0.0003 x 0.3 (the D2 factor applied to kappa as well)


def write(path, text):
    Path(path).write_text(text); os.chmod(path, 0o644)


def main():
    for g, pfx, pol, klr in RUNS:
        write(P / "manifests" / ("t19_%s.txt" % g), "t3 N242 M2 %s 1\n" % pol)
        env = "export T2_PFX=%s T2_R10=1 T2_R10_START=r10/proto2_nyc T2_EPOCHS=30 T2_VAL_DAYS=8 T2_VAL_EVERY=5 T2_CKPT_EVERY=5 T2_EXTRA=\"%s\" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2\n" % (pfx, EXTRA)
        if klr:
            env = env.replace("OMP_NUM_THREADS=2", "T2_KAPPA_LR=%s OMP_NUM_THREADS=2" % klr, 1)
        body = (env + "hostname; date; nvidia-smi --query-gpu=name,memory.total --format=csv | head -3; free -g | head -2\npython platform/check_env.py || true\n"
                "python platform/job_packer.py --manifest platform/manifests/t19_%s.txt --device cuda\n"
                "# main criterion: CRN test of the epoch-30 policy (the validation-selected epoch was scored by post_run)\n"
                "python tools/t2_crn.py --setting N242 --policy %s --start warm --seed 1 --t3 --market M2 --w 0.25 --n_epochs 30 --epochs 30\n"
                "df -h \"$RLP_ROOT\" | tail -1; du -sh \"$RLP_ROOT\"/RL_pricing_modified/models/*%s* 2>/dev/null | tail -3\n") % (g, pol, pfx)
        write(P / "jsub" / ("gpu_t19_%s.jsub" % g), HEAD.format(name="gpu_t19_" + g)
              + "# nyc242_sb seed 1, 30 epochs, %s, D2 setting (epoch-0 validation, exploration noise x 0.25, actor lr 3e-6), light checkpoints.  A crash cannot be resumed (light checkpoints): delete the d19 run folders and resubmit.\n" % pol + PRE + body)
    print("wrote 2 gpu jsub + manifests")


if __name__ == "__main__":
    main()
