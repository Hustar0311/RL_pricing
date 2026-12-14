#!/usr/bin/env python
"""Writes the platform plan / manifest files (run on the local machine, commit the result):  python platform/make_plans.py
 plans/nyc_timing_gpu.json    2 jobs x 2 epochs: NYC-242 original P0, nyc242_sb P2-K (device cuda; jsub/timing_gpu.jsub)
 plans/nyc_timing_cpu.json    the same two jobs with --device cpu (jsub/timing_cpu.jsub, only if NYC_CPU=1)
 plans/nyc30_pilot.json       NYC-30 original P0, 100 epochs                                (templates/pilot)
 plans/nyc_t8_t9.json         T8 (P0 / P1 / P1.5 / P2-K, M2 and M1) and T9 (P2-K vs P1.5 / P2, K comparison), 3 seeds; epochs = EPOCHS (decide after the timing job)
 manifests/t8_t9.txt          one `plan platform/plans/nyc_t8_t9.json <job>` line per job (job_packer.py)
 manifests/t10_s1m2.txt       round 10 task 3: S1 x M2, P0 / P1S3 / P1.5S / P2S / P2KS x seeds 1-5 (25 lines; T2_R10=1 is set by _common.sh)
 manifests/t10_rest.txt       round 10 decision 4: every other T3 cell (S0: M0/M1/M2, S1: M0/M1) x 5 seeds, 105 lines; same T2_R10 convention
 (manifests/t3_rest.txt is the legacy-order T3 queue and is no longer written)
NYC warm starts (residual_start files) come from tools/t3_nyc_static.py (artifacts/v2_runs/t3_static/nyc_*.json) and are written to platform/starts/ by this script when those results exist."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
EPOCHS = 100
BASE = ["--pricing_alg", "TD3_CNN", "-m", "train", "-sa", "Gaussian", "-pd", "0", "-pe", "0", "-ac", "--action_mode", "share", "--passenger_wait_sensitivity", "0.1",
        "--income_window", "30", "--loss_aversion", "1.0", "--share_period", "30", "--batch_size", "32", "--device", "cuda", "--keep_checkpoints", "1",
        "--run_class", "smoke", "--allow_draft_driver_params", "--disable_process_audit",
        "--driver_preset", "sd_v2e_w025_bdB", "--driver_preset_json", "configs/driver_model_v2e_w025_bdB.json", "--driver_decision_timing", "before_dispatch"]   # round 10: driver decisions are drawn before dispatch; kappa calibrated to target B
SC = {"orig242": ("../RL_pricing_baseline/nyc_small/", "nyc242"), "sb242": ("../scenarios/nyc242_sb/", "nyc242_sb"), "orig30": ("../scenarios/nyc_agg30/", "nyc30")}


def job(name, sc, policy, seed, epochs, market="M2", extra=()):
    d, key = SC[sc]
    a = ["--n_epochs", str(epochs), "--seed", str(seed), "--passenger_model", market, "-d", d, "--driver_preset_scenario", key, "--share_policy", policy, "-n", name] + list(extra)
    return {"name": name, "args": a}


def dump(path, jobs, epochs):
    Path(ROOT / path).write_text(json.dumps({"defaults": BASE, "jobs": jobs}, indent=1))
    return len(jobs)


def main():
    (ROOT / "platform" / "plans").mkdir(exist_ok=True); (ROOT / "platform" / "manifests").mkdir(exist_ok=True)
    k4 = ["--share_groups", "../scenarios/nyc242_sb/groups_k4.npy"]
    tj = [job("timing_nyc242_orig_p0", "orig242", "P0", 5, 2, "M0"), job("timing_nyc242_sb_p2k", "sb242", "P2", 5, 2, "M2", k4)]
    dump("platform/plans/nyc_timing_gpu.json", tj, 2)
    cpu = dict(defaults=[("cpu" if x == "cuda" else x) for x in BASE], jobs=[dict(j, name=j["name"] + "_cpu", args=[(a + "_cpu" if a == j["name"] else a) for a in j["args"]]) for j in tj])
    Path(ROOT / "platform/plans/nyc_timing_cpu.json").write_text(json.dumps(cpu, indent=1))
    dump("platform/plans/nyc30_pilot.json", [job("pilot_nyc30_orig_p0", "orig30", "P0", 5, 100, "M0")], 100)
    jobs = []
    for market in ("M2", "M1"):
        for seed in (1, 2, 3):
            jobs.append(job("t8_%s_nyc242_orig_P0_s%d" % (market, seed), "orig242", "P0", seed, EPOCHS, "M0" if market == "M2" else "M1"))
            for pol, ex in (("P1", []), ("P1.5", []), ("P2", k4)):
                if market == "M1" and pol == "P1.5":
                    continue
                jobs.append(job("t8_%s_nyc242_sb_%s%s_s%d" % (market, pol, "K" if ex else "", seed), "sb242", pol, seed, EPOCHS, market, ex))
    for seed in (1, 2, 3):
        jobs.append(job("t9_nyc242_sb_P2perzone_s%d" % seed, "sb242", "P2", seed, EPOCHS, "M2"))
    n = dump("platform/plans/nyc_t8_t9.json", jobs, EPOCHS)
    Path(ROOT / "platform/manifests/t8_t9.txt").write_text("".join("plan platform/plans/nyc_t8_t9.json %s\n" % j["name"] for j in jobs))
    Path(ROOT / "platform/manifests/t10_s1m2.txt").write_text("".join("t3 S1 M2 %s %d\n" % (p, sd) for p in ("P0", "P1S3", "P1.5S", "P2S", "P2KS") for sd in range(1, 6)))
    cls = {"M0": ("P0", "P1S3", "P1.5S", "P2S"), "M1": ("P0", "P1S3", "P1.5S", "P2S"), "M2": ("P0", "P1S3", "P1.5S", "P2S", "P2KS")}
    Path(ROOT / "platform/manifests/t10_rest.txt").write_text("".join("t3 %s %s %s %d\n" % (st, m, p, sd) for st, m in (("S0", "M2"), ("S0", "M1"), ("S0", "M0"), ("S1", "M1"), ("S1", "M0")) for p in cls[m] for sd in range(1, 6)))
    print("t8_t9 jobs:", n)


if __name__ == "__main__":
    main()
