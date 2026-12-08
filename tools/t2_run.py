#!/usr/bin/env python
"""Round 6 task 5: T2 reinforcement-learning judgement runs on S0 / S1 (P0, P1, P2; cold start vs warm start = residual form around the T1 optimum).
  python tools/t2_run.py --setting S1 --policy P1 --start warm --seed 5 [--epochs 100] [--dry_run]
Driver model: preset sd_v2e (state dependence, 'entered' income signal, recalibrated kappa for S1), passenger model M2 (spec says M1:
see the report -- the grid kappa calibration and the T1 references are M2).  Warm start: --residual_start with the T1 optimum
(P0: constant-price optimum at s = 0.75; P1/P2: (p*, s*)).  Logs: artifacts/v2_runs/t2/<name>.log, registry: t2/registry.jsonl
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT.parent
OUT = WORK / "artifacts" / "v2_runs" / "t2"
PRESET = WORK / "artifacts" / "nyc_driver_params" / "driver_model_v2e_draft.json"
DATA = {"S0": "grid_small_dynamic/4/4/", "S1": "../scenarios/supply_binding/"}
GAMMA = {"S0": "0.1", "S1": "0.5"}


def build(a):
    name = "t2_{}_{}_{}_seed{}".format(a.setting, a.policy, a.start, a.seed)
    args = ["--pricing_alg", "TD3_CNN", "-m", "train", "--n_epochs", str(a.epochs), "--seed", str(a.seed), "-sa", "Gaussian", "-pd", "0", "-pe", "0", "-ac",
            "--action_mode", "share", "--passenger_model", a.passenger_model, "--passenger_wait_sensitivity", GAMMA[a.setting], "--income_window", "30",
            "--loss_aversion", "1.0", "--share_period", "30", "--val_every", "5", "--keep_checkpoints", "2", "--batch_size", "32", "--device", "cpu",
            "--run_class", "formal", "--allow_draft_driver_params", "--disable_process_audit", "-d", DATA[a.setting], "--share_policy", a.policy,
            "--driver_preset", "sd_v2e", "--driver_preset_json", str(PRESET), "--driver_preset_scenario", a.setting, "-n", "t2"]
    if a.start == "warm":
        t1 = json.loads((WORK / "artifacts" / "v2_runs" / "t1_r6" / "{}.json".format(a.setting)).read_text())
        start = dict(p_star=t1["const_p_s075"]["p_star"] if a.policy == "P0" else t1["p_star"], s_star=0.75 if a.policy == "P0" else t1["s_star"])
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / "{}_start.json".format(name)
        path.write_text(json.dumps(start))
        args += ["--residual_start", str(path), "--residual_zero_init"]
        if a.policy == "P1":
            args += ["--kappa_init", str(start["s_star"])]
    return name, args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=list(DATA))
    ap.add_argument("--policy", required=True, choices=["P0", "P1", "P2"])
    ap.add_argument("--start", required=True, choices=["cold", "warm"])
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--passenger_model", default="M2")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    name, args = build(a)
    OUT.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(ROOT / "main.py")] + args + (["--dry_run"] if a.dry_run else [])
    env = dict(os.environ, OMP_NUM_THREADS="5", MKL_NUM_THREADS="5", TMPDIR=str(WORK / "tmp"))
    t0 = time.time()
    with open(OUT / "{}.log".format(name), "w") as log:
        rc = subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT)).decode().strip()
    with open(OUT / "registry.jsonl", "a") as reg:
        reg.write(json.dumps(dict(name=name, args=args, exit_code=rc, seconds=time.time() - t0, code_commit=commit, preset_file_sha256=__import__("hashlib").sha256(PRESET.read_bytes()).hexdigest())) + "\n")
    print(name, "exit", rc, "%.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
