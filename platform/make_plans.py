#!/usr/bin/env python
"""Writes the platform plan / manifest files (run on the local machine, commit the result):  python platform/make_plans.py
 plans/nyc_timing_w025.json   2 jobs x 2 epochs: NYC-242 original P0, nyc242_sb P2-K        (templates/timing)
 plans/nyc30_pilot.json       NYC-30 original P0, 100 epochs                                (templates/pilot)
 plans/nyc_t8_t9.json         T8 (P0 / P1 / P1.5 / P2-K, M2 and M1) and T9 (P2-K vs P1.5 / P2, K comparison), 3 seeds; epochs = EPOCHS (decide after the timing job)
 manifests/t8_t9.txt          one `plan platform/plans/nyc_t8_t9.json <job>` line per job (job_packer.py)
 manifests/t3_rest.txt        the remaining T3 queue (for the CPU pool)
NYC warm starts (residual_start files) come from tools/t3_nyc_static.py (artifacts/v2_runs/t3_static/nyc_*.json) and are written to platform/starts/ by this script when those results exist."""
import json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
EPOCHS = 100
BASE = ["--pricing_alg", "TD3_CNN", "-m", "train", "-sa", "Gaussian", "-pd", "0", "-pe", "0", "-ac", "--action_mode", "share", "--passenger_wait_sensitivity", "0.1",
        "--income_window", "30", "--loss_aversion", "1.0", "--share_period", "30", "--batch_size", "32", "--device", "cuda", "--keep_checkpoints", "1",
        "--run_class", "smoke", "--allow_draft_driver_params", "--disable_process_audit",
        "--driver_preset", "sd_v2e_w025", "--driver_preset_json", "configs/driver_model_v2e_w025.json"]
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
    dump("platform/plans/nyc_timing_w025.json", [job("timing_nyc242_orig_p0", "orig242", "P0", 5, 2, "M0"), job("timing_nyc242_sb_p2k", "sb242", "P2", 5, 2, "M2", k4)], 2)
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
    q = ROOT.parent / "artifacts" / "v2_runs" / "t3" / "t3_queue.txt"
    if q.exists():
        Path(ROOT / "platform/manifests/t3_rest.txt").write_text("".join("t3 " + l for l in q.read_text().splitlines(True)))
    print("t8_t9 jobs:", n)


if __name__ == "__main__":
    main()
