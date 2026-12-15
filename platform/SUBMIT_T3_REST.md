# SUPERSEDED by platform/plans/R11_PLAN.md (round 11: 130 runs incl. S1 x M2, 60 cores x 12 packers, scripts cpu_t11_grid_00..10).  Kept for history.

# T3 rest (S0 x M0/M1/M2, S1 x M0/M1; 105 runs): submit plan — nothing submitted

Prerequisites (do not submit before all of them):
1. Platform stage A timing result is back and the per-epoch time of the grid run on `common` is known (needed for the wall-clock request).
2. The protocol-v2 static solutions exist for all five cells and were uploaded: `artifacts/v2_runs/r10/proto2/{S0_M0,S0_M1,S0_M2,S1_M0,S1_M1}_start_{P0,P1,b}.json` (`bash platform/pack_upload.sh` copies them; re-run it and upload the new tarball A and its sha256).
3. The check `python platform/check_env.py` passes on `common`.

Layout: 10 jobs, 11 packers per job (one run each, 5 threads, 55 of the 56 requested cores).  Manifest lines 0–104; job k covers lines k*11 … k*11+10 (job 9 has 6 lines; the extra packers exit at once).
Per-user limits: <= 10 running, <= 2 queued: submit two jobs, then one more each time one starts (or all ten if the scheduler accepts the queue).

```
for k in 0 1 2 3 4 5 6 7 8 9; do  START=$((k*11)) jsub < platform/jsub/cpu_t3_rest.jsub; done      # waves of <= 2 queued
```
Expected cost (placeholder until the timing is in): a grid run is 54–67 min locally (5 threads); at 0.5–1x speed on `common` that is 1–2 h wall per job and about 56 cores x 0.04 yuan x 2 h x 10 jobs = 45 yuan at most.

After the jobs: `python platform/verify_t3.py --manifest platform/manifests/t10_rest.txt` (read-only; copy the script outside the checkout first, README 3a); then `tools/r10_summary.py`-style tables per cell.
