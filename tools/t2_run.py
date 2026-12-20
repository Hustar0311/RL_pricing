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
DATA = {"S0": "grid_small_dynamic/4/4/", "S1": "../scenarios/supply_binding/", "S1r1": "../scenarios/supply_binding_s1/", "S1r2": "../scenarios/supply_binding_s2/", "S1r3": "../scenarios/supply_binding_s3/", "N30": "../scenarios/nyc30_sb/", "N242": "../scenarios/nyc242_sb/", "O242": "../RL_pricing_baseline/nyc_small/"}
GAMMA = {"S0": "0.1", "S1": "0.5", "S1r1": "0.5", "S1r2": "0.5", "S1r3": "0.5", "N30": "0.1", "N242": "0.1", "O242": "0.1"}
# round 11: NYC settings (T8 / T9).  N30 = nyc30_sb, N242 = nyc242_sb, O242 = NYC-242 original (price only, market M0).  Always the bdB preset, whole-horizon (2880 min) validation and 10 CRN test days;
# warm starts <T2_R10_START>/<cell>_start_*.json with cell = sb30_M2, sb_M2, orig_M0 (tools/r10_proto.py --nyc).
# round 11 single-sided markets: T3c = driver-side BR only (passenger original rule, bdB driver preset); M3 = passenger-side BR only (passenger entry M2, original M0 driver rules)
PMODEL = {"T3c": "M0", "M3": "M2"}
NYC = {"N30": dict(key="nyc30_sb", cell="sb30_M2"), "N242": dict(key="nyc242_sb", cell="sb_M2"), "O242": dict(key="nyc242", cell="orig_M0")}


NEWSET = ("S1r1", "S1r2", "S1r3")   # round 14: settings that have a DATA entry and need configs/driver_model_v2e_w025_bdB_f2.json
VARIANTS = {"P0": ("P0", ""), "P1": ("P1", ""), "P1.5": ("P1.5", ""), "P2": ("P2", ""), "P2K": ("P2", "K4"), "P2S": ("P2", "S"), "P2N": ("P2", "N"), "P2D": ("P2", "D"),
            # round 7, w = 0.25 queue: S = stabilised (share-row actor lr x 0.1, residual clip +-0.2; P1: kappa_lr 0.001), always with --log_action_stats
            "P1S": ("P1", "S1"), "P1.5S": ("P1.5", "S15"), "P2KS": ("P2", "K4S"),
            "P1S3": ("P1", "S13"),
            "P1.5S4": ("P1.5", "S15T4"), "P2S4": ("P2", "ST4"),
            "P1.5SC": ("P1.5", "S15C"),
            # round 15 task A: as P1.5SC (warm start from the constant solution, residual clip +-0.2) with the share-row actor lr multiplier 1.0 / 0.3 instead of 0.1
            "P1.5SClr1": ("P1.5", "S15Clr1"), "P1.5SClr03": ("P1.5", "S15Clr03"),
            # round 16: as P1.5SClr03 (share-row lr x 0.3, constant-solution warm start) with a fixed day-clock input instead of the learned per-minute embedding
            "P1.5SC_sincos": ("P1.5", "S15Cclksin"), "P1.5SC_onehot4": ("P1.5", "S15Cclkoh4")}   # round 14 U3: P1.5S stabilised, warm start from the CONSTANT static solution (P1 start file) instead of (b)   # T2b: stabilised, warm start from the 4-period static optimum (price and share by period)   # P1S3: P1S with kappa_lr 0.0003 (after the kappa drift of P1S, user decision 2026-12-09)
T2B = ("P1.5S4", "P2S4")
SC_FAMILY = ("P1.5SC", "P1.5SClr1", "P1.5SClr03", "P1.5SC_sincos", "P1.5SC_onehot4")   # warm start from the constant (P1) start file
LR_OF = {"P1.5SClr1": 1.0, "P1.5SClr03": 0.3, "P1.5SC_sincos": 0.3, "P1.5SC_onehot4": 0.3}
CLOCK_OF = {"P1.5SC_sincos": "sincos", "P1.5SC_onehot4": "onehot4"}   # round 16 --clock_encoding        # share-row actor lr multiplier of the round-15 variants (all others: LR_SCALE)
STAB = ("P1S", "P1.5S", "P2KS", "P2S", "P1S3") + SC_FAMILY + T2B
W025 = dict(preset="sd_v2e_w025", file="configs/driver_model_v2e_w025.json", t1="artifacts/v2_runs/r7_gradient/t1_w0p25")
K_GROUPS = 4
R10 = bool(os.environ.get("T2_R10"))      # round 10: T3-style runs under before_dispatch with target-B kappa (preset sd_v2e_w025_bdB), names t10_*, warm starts from r10/static_B
PFX = os.environ.get("T2_PFX") or ("t10" if R10 else "t3")   # T2_PFX=timing: run names timing_*, so timing runs never look like formal t10_* runs
NOISE_SCALE = 0.1   # P2N: share exploration noise x 0.1
LR_SCALE = 0.1      # P2S: share-row actor update x 0.1
CLIP = 0.2          # P2S: |share - s*| <= 0.2


def group_file(setting, k=K_GROUPS):
    if setting in NYC:   # NYC scenarios ship their own K = 4 zone groups
        return (ROOT / DATA[setting]).resolve() / "groups_k4.npy"
    """Zone groups for P2-K.  Grid (16 zones, 4 x 4 row-major): K = 4 spatial 2 x 2 blocks (spec section 14, T9);
    set T2_GROUPS=demand for origin-demand quartiles instead."""
    import numpy as np
    OUT.mkdir(parents=True, exist_ok=True)
    if os.environ.get("T2_GROUPS", "block") == "block":
        side = int(round(np.sqrt(16)))
        groups = np.array([(z // side // 2) * 2 + (z % side) // 2 for z in range(side * side)])
        path = OUT / "groups_{}_block2x2.npy".format(setting)
    else:
        folder = (ROOT / DATA[setting]).resolve()
        dd = np.load(folder / "dd_train.npy", mmap_mode="r")
        per_origin = np.asarray(dd).reshape(dd.shape[0], dd.shape[1], -1).sum(axis=(0, 2))
        groups = (per_origin.argsort().argsort() * k // len(per_origin)).astype(int)
        path = OUT / "groups_{}_k{}.npy".format(setting, k)
    np.save(path, groups)
    return path


def build(a):
    share_policy, variant = VARIANTS[a.policy]
    w025 = a.w == 0.25
    t3, market = getattr(a, "t3", False), getattr(a, "market", "M2")
    tag = (PFX if t3 else "t2") + variant + ("W25" if w025 else "") + ("" if a.seed == 5 else "s{}".format(a.seed))
    name = "t2_{}_{}_{}_seed{}".format(a.setting, a.policy, a.start, a.seed) if not w025 else "t2w25_{}_{}_{}_seed{}".format(a.setting, a.policy, a.start, a.seed)
    if t3:   # round 8: T3 main experiment, always sd_v2e_w025 and a warm start from the static reference of the cell (tools/t3_static.py)
        name = "{}_{}_{}_{}_seed{}".format(PFX, a.setting, market, a.policy, a.seed)
    preset_name, preset_file = ("sd_v2e_w025", WORK / "RL_pricing_modified" / W025["file"]) if w025 else ("sd_v2e", PRESET)
    if t3 and (R10 and market not in ("M0", "M3") or a.setting in NYC):
        preset_name, preset_file = "sd_v2e_w025_bdB", WORK / "RL_pricing_modified" / "configs" / "driver_model_v2e_w025_bdB.json"
    if t3 and a.setting in NEWSET and market not in ("M0", "M3"):   # round 14 settings: own driver-model file (copy of the bdB preset plus their entries)
        preset_name, preset_file = "sd_v2e_w025_bdB", WORK / "RL_pricing_modified" / "configs" / "driver_model_v2e_w025_bdB_f2.json"
    if t3 and market in ("M0", "M3") and a.setting not in NYC:   # round 8: M0 = original rules on both sides (own preset file; sd_v2e_w025 untouched)
        preset_name, preset_file = "m0_v0rules", WORK / "RL_pricing_modified" / "configs" / "driver_model_m0_v0rules.json"
    args = ["--pricing_alg", "TD3_CNN", "-m", "train", "--n_epochs", str(a.epochs), "--seed", str(a.seed), "-sa", "Gaussian", "-pd", "0", "-pe", "0", "-ac",
            "--action_mode", "share", "--passenger_model", PMODEL.get(market, market) if t3 else a.passenger_model, "--passenger_wait_sensitivity", GAMMA[a.setting], "--income_window", "30",
            "--loss_aversion", "1.0", "--share_period", "30", "--val_every", os.environ.get("T2_VAL_EVERY", "5"), "--keep_checkpoints", "2", "--batch_size", "32", "--device", os.environ.get("T2_DEVICE", "cpu"),
            "--run_class", "formal", "--allow_draft_driver_params", "--disable_process_audit", "-d", DATA[a.setting], "--share_policy", share_policy,
            "--driver_preset", preset_name, "--driver_preset_json", str(preset_file), "--driver_preset_scenario", NYC[a.setting]["key"] if a.setting in NYC else a.setting, "-n", tag + ("SMK" if getattr(a, "smoke", False) else "")]
    if t3 and R10:
        args += ["--driver_decision_timing", "before_dispatch"]
    if a.setting in NYC:
        args += ["--crn_zone_detail"]   # round 17: zone-level price of the frozen policy in the CRN test files
        # whole 2880-minute horizon scoring (as the static references), 10 CRN test days; full checkpoints (they hold the replay) every 10 epochs; validation every 20 epochs (T2_VAL_EVERY overrides)
        args += ["--eval_full_horizon", "--crn_days", "10", "--checkpoint_every", os.environ.get("T2_CKPT_EVERY", "10")]
        args[args.index("--val_every") + 1] = os.environ.get("T2_VAL_EVERY", "20")
        if os.environ.get("T2_REPLAY_EPOCHS"):
            args += ["--replay_epochs", os.environ["T2_REPLAY_EPOCHS"]]
    if os.environ.get("T2_EXTRA"):   # round 18: extra main.py arguments for diagnostic groups (space separated; the group is told apart by T2_PFX)
        args += os.environ["T2_EXTRA"].split()
    if os.environ.get("T2_VAL_DAYS"):   # round 11: N validation days for checkpoint selection (default 3 = unchanged)
        args += ["--validation_days", os.environ["T2_VAL_DAYS"]]
    if a.policy in ("P2K", "P2KS"):
        args += ["--share_groups", str(group_file(a.setting))]
    if a.policy in ("P2S", "P1.5S", "P2KS") + SC_FAMILY + T2B:
        args += ["--share_actor_lr_scale", str(LR_OF.get(a.policy, LR_SCALE)), "--share_residual_clip", str(CLIP)]
    if a.policy in CLOCK_OF:
        args += ["--clock_encoding", CLOCK_OF[a.policy]]
    if a.policy == "P1S":
        args += ["--kappa_lr", "0.001"]
    if a.policy == "P1S3":
        args += ["--kappa_lr", os.environ.get("T2_KAPPA_LR", "0.0003")]   # round 19: T2_KAPPA_LR overrides (kappa_lr is part of the checkpoint contract: scoring needs the same value)
    if a.policy in STAB:
        args += ["--log_action_stats"]
    if a.policy == "P2D":
        args += ["--log_action_stats"]
    if a.policy == "P2N":
        args += ["--share_noise_scale", str(NOISE_SCALE)]
    if a.start == "warm":
        if t3:
            cls = "P0" if share_policy == "P0" else ("P1" if (share_policy == "P1" or a.policy in SC_FAMILY) else "b")
            sfile = WORK / "artifacts" / "v2_runs" / (os.environ.get("T2_R10_START", "r10/static_B") if R10 else "t3_static") / "{}_start_{}.json".format(NYC[a.setting]["cell"] if a.setting in NYC else "{}_{}".format(a.setting, market), cls)
            args += ["--residual_start", str(sfile), "--residual_zero_init"]
            if share_policy == "P1":
                args += ["--kappa_init", str(json.loads(sfile.read_text())["s_star"])]
            return name, args
        if a.policy in T2B:
            args += ["--residual_start", str(WORK / "artifacts" / "v2_runs" / "t2b" / "start_b.json"), "--residual_zero_init"]
            return name, args
        t1dir = WORK / W025["t1"] if (w025 and a.setting != "S0") else WORK / "artifacts" / "v2_runs" / "t1_r6"   # S0: w barely matters (-0.7%), T1 of round 6 kept
        t1 = json.loads((t1dir / "{}.json".format(a.setting)).read_text())
        start = dict(p_star=t1["const_p_s075"]["p_star"] if share_policy == "P0" else t1["p_star"], s_star=0.75 if share_policy == "P0" else t1["s_star"])
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / "{}_start.json".format(name)
        path.write_text(json.dumps(start))
        args += ["--residual_start", str(path), "--residual_zero_init"]
        if share_policy == "P1":   # (also P1S)
            args += ["--kappa_init", str(start["s_star"])]
    return name, args


def guard_existing(args, name):
    """Refuse to start when the run's model folder already holds checkpoints (stale files would be mixed into the new run)."""
    out = subprocess.run([sys.executable, str(ROOT / "main.py")] + args + ["--dry_run"], cwd=str(ROOT), capture_output=True, text=True).stdout
    try:
        folder = Path(json.loads(out[out.index("{"):])["paths"]["models"])
    except ValueError:
        return
    old = sorted(folder.rglob("joint_checkpoint_*.pt"))
    if old:
        sys.exit("{}: {} checkpoint(s) already in {} -- refusing to start; use a new run name/seed or pass --resume N".format(name, len(old), folder))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--setting", required=True, choices=list(DATA))
    ap.add_argument("--policy", required=True, choices=list(VARIANTS))
    ap.add_argument("--start", default="warm", choices=["cold", "warm"])
    ap.add_argument("--seed", type=int, default=5)
    ap.add_argument("--w", type=float, default=1.0, help="0.25: the w = 0.25 preset (sd_v2e_w025) and the T1 optimum of that preset; 1 = round-6 setting")
    ap.add_argument("--epochs", type=int, default=int(os.environ.get("T2_EPOCHS", "100")))
    ap.add_argument("--passenger_model", default="M2")
    ap.add_argument("--t3", action="store_true", help="round 8: T3 run (name t3_<setting>_<market>_<policy>_seed<n>, sd_v2e_w025, warm start from tools/t3_static.py output)")
    ap.add_argument("--smoke", action="store_true", help="round 8 check run: 1 epoch under a separate tag (folder), never mixed with real runs")
    ap.add_argument("--market", default="M2", choices=["M0", "M1", "M2", "M3", "T3c"])
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--auto_resume", action="store_true", help="resume from the newest joint_checkpoint_<k>.pt of this run's folder if there is one (platform jobs); a finished run (train_log_<epochs>.csv) exits 0 at once")
    ap.add_argument("--resume", type=int, default=0, help="resume from this epoch's checkpoint; without it an output folder that already holds checkpoints is an error")
    a = ap.parse_args()
    if a.t3:
        a.w, a.start = 0.25, "warm"
    if a.smoke:
        a.epochs = 1
    name, args = build(a)
    OUT.mkdir(parents=True, exist_ok=True)
    if a.auto_resume and not a.resume:
        import re
        out = subprocess.run([sys.executable, str(ROOT / "main.py")] + args + ["--dry_run"], cwd=str(ROOT), capture_output=True, text=True).stdout
        paths = json.loads(out[out.index("{"):])["paths"]
        if (ROOT / paths["results"] / "train_log_{}.csv".format(a.epochs)).exists():
            print(name, "already finished"); return
        ks = [int(m.group(1)) for q in (ROOT / paths["models"]).glob("joint_checkpoint_*.pt") for m in [re.search(r"_(\d+)\.pt$", q.name)] if m]
        a.resume = max(ks) if ks else 0
    if a.resume:
        args += ["--resume", str(a.resume)]
    else:
        guard_existing(args, name)
    cmd = [sys.executable, str(ROOT / "main.py")] + args + (["--dry_run"] if a.dry_run else [])
    omp = os.environ.get("T2_OMP", "5")
    env = dict(os.environ, OMP_NUM_THREADS=omp, MKL_NUM_THREADS=omp, TMPDIR=str(WORK / "tmp"))
    t0 = time.time()
    with open(OUT / "{}.log".format(name), "w") as log:
        rc = subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL).decode().strip()
    except (OSError, subprocess.CalledProcessError):   # platform copy without .git (git archive): the COMMIT file written at packing time
        commit = (ROOT / "COMMIT").read_text().strip() if (ROOT / "COMMIT").exists() else "unknown"
    with open(OUT / "registry.jsonl", "a") as reg:
        reg.write(json.dumps(dict(name=name, args=args, exit_code=rc, seconds=time.time() - t0, code_commit=commit, preset_file_sha256=__import__("hashlib").sha256(Path(args[args.index("--driver_preset_json") + 1]).read_bytes()).hexdigest())) + "\n")
    print(name, "exit", rc, "%.0f s" % (time.time() - t0))
    if rc != 0:   # a failed or killed training run must not look like success to the caller (queue_run, job_packer)
        sys.exit(128 - rc if rc < 0 else rc)   # killed by signal n -> 128 + n, as a shell reports it


if __name__ == "__main__":
    main()
