# Platform job package (school cluster, Jhinno UniScheduler)  — nothing here has been submitted

Branch `v2/decoupled-share-scalable`.  The cluster facts below are the platform's own (Appendix A of the round-8 task book); the job scripts are templates to edit once.

## 0a. Static search protocol (v2, 2026-12-15) — applies to every static reference, NYC and platform included
Full text: vault note `RL文档数据库/30-实验/静态搜索协议.md`; implementation `tools/r10_proto.py` (one cell), `tools/r10_proto_all.py` (all grid cells), `tools/r10_q4`-style cell lists live in the latter.
- Search days: 3 sets of 8 (D0 = seeds 101-108, D1 = 111-118, D2 = 121-128); validation 301-303 and test 201-220 are never used for search.
- Search seeds: 3, for the constant (p*, s*) AND the 4-period (b); seed j uses D_j (and rng seed j for the (b) evolution strategy).
- Constant: coarse grid p 0.9-3.0 step 0.1 x s 0.05-0.80 step 0.05 on D0, then a fine grid (p +-0.1, s +-0.05, step 0.025 for both) on all 24 search days; seed-j solution = argmax of the mean over D_j.
- (b): evolution strategy (8 generations x 14, sigma decay 0.8, elite 4) + 3 rounds of batch coordinate search (16 neighbours), started at the selected constant.
- Selection: of the 3 candidates the best mean profit over the pooled 24 search days; report the 3 test-day profits (range).  Test days never select anything.
- Every fine-grid constant point is also evaluated on the 20 test days (`<cell>_constgrid.json`) for the allocation robustness check.
- Cost: about 22 min per grid cell on 14 local processes (S0xM0).  NYC jobs (2880-minute days) scale with the number of simulated days: plan the job split from the timing results, not from this figure.

## 0b. Round 11 plan (2026-12-15) — full text: `platform/plans/R11_PLAN.md`; nothing submitted

Generator: `python platform/make_plans_r11.py` (manifests `manifests/t11_*.txt`, scripts `jsub/{cpu,gpu}_t11_*.jsub`, gate plan `plans/t11_gate.json`).  Only plans the user confirmed go to the FIRST_RUN session.

| Batch | Jobs | Queue | Content | Wall | Cost |
|---|---|---|---|---|---|
| A static | `cpu_t11_static_{sb242,sb30,orig}` | common, 60 cores | protocol v2 on NYC (sb242 / sb30 full; original = price only) | 7.5 / 2 / 1 h | about 26 yuan |
| B grid | `cpu_t11_grid_00..10` | common, 60 cores, 12 x 5 threads | 130 runs (S1xM2 25 + T3-rest 105), 8 validation days | about 1 h per job, about 2 h in all | about 26 yuan |
| C gates | `gpu_t11_gate_{o242,sb}` | gpu_old | 12 epochs: steady-state time, RSS, checkpoint size | 4.5 / 1.8 h | about 5 yuan |
| D T9 | `gpu_t11_t9_n242_s1..3`, `gpu_t11_t9_n30` | gpu_old, 1 card each | P1.5S / P2S / P2KS on nyc242_sb (3 seeds), nyc30_sb (4 seeds) | about 37 h | about 119 yuan |
| E T8 | `gpu_t11_t8_s1..3` | gpu_old, 1 card each | NYC-242 original, price only, 3 seeds | about 39 h | about 94 yuan |

Code switches added in round 11 (all defaults unchanged): `--validation_days N` (env `T2_VAL_DAYS`), `--checkpoint_every N` (replay-carrying checkpoints only every N epochs), `--replay_epochs K` (env `T2_REPLAY_EPOCHS`), `--eval_full_horizon` / `--crn_days` (NYC scores the first 2880 held-out minutes like the static references; NYC settings `N30`, `N242`, `O242` in `tools/t2_run.py`).
Tools: `platform/resubmit.py` (open / failed manifest lines -> redo manifest), `platform/retrieval.py` (list of the only files to bring back).

## 0. Platform facts (Appendix A)
- Queue `common`: 9 CPU nodes, 64 cores / 256 GB each, RedHat 7.8.  Queue `gpu_old`: 1 node, 4 x RTX 3090 (24 GB), glibc 2.17, **exclusive mode** (one job per card), no MIG.
- 2 TB free quota on a parallel file system.  Home directories and conda environments are **separate per resource pool** (CPU pool and GPU pool): set up the environment twice.
- Per user: <= 10 running and <= 2 queued jobs, <= 10 days per job.  No root, user-space installs only; conda wheels work, self-compiled binaries do not (glibc 2.17).
- Batch submission only from the SSH login node with `jsub` (the web portal cannot submit).  Commands: `jsub < script`, `jjobs -u $USER` (list), `jjobs -l <id>` (details), `jctrl kill|stop|resume <id>`, `module avail|load` (site modules).

## 1. Environment (once per pool)
1. Upload the Miniconda installer, `bash Miniconda3-latest-Linux-x86_64.sh -b -p $ROOT/miniconda3`.
2. `bash RL_pricing_modified/platform/setup_env.sh $ROOT cu121` on the GPU pool (use `cu118` if `nvidia-smi` in a GPU job shows a driver < 525); `bash ... setup_env.sh $ROOT` (CPU wheel) on the CPU pool.
   Pins: Python 3.8, torch 2.4.1, numpy 1.24.3, scipy 1.10.1, pandas 2.0.3.
3. `python platform/check_env.py` (PASS/FAIL list; inside a GPU job it also multiplies on the card).  Every template runs it first.
4. Layout under `$ROOT`: `RL_pricing_modified/` (git clone, this branch), `RL_pricing_baseline/nyc_small/` (9.4 GB, checksums in the vault note 算力平台上机说明), `scenarios/{nyc242_sb,nyc_agg30,...}`, `artifacts/{nyc_driver_params,v2_runs}`, `tmp/`, `logs/`.  `bash platform/make_derived.sh $ROOT` rebuilds `scenarios/nyc242_sb`.

## 2. Templates (`platform/jsub/`, edit `RLP_ROOT` in `_common.sh`; directive spelling: check `jsub -h` once)
| script | queue | resource | content |
|---|---|---|---|
| `timing.jsub` | gpu_old | 8 cores, 1 GPU | NYC-242 original P0 and `nyc242_sb` P2-K, 2 epochs each -> the first real GPU time per epoch and memory peak |
| `pilot.jsub` | gpu_old | 8 cores, 1 GPU | NYC-30 original P0, 100 epochs (end-to-end check of a full run) |
| `formal_batch.jsub` | gpu_old | 8 cores, 1 GPU | T8/T9 manifest slice (`START`, `END`) through `job_packer.py`; submit at most 4 at once (4 cards) |
| `cpu_t3_batch.jsub` | common | 24 cores | 4 parallel CPU training processes (5 threads, about 1 GB each for the grid; NYC-30 0.7 GB; NYC-242 5–8 GB, so at most 2 per 24-core job) |
| `cpu_nyc_static.jsub` | common | 16 cores | the two NYC static-reference processes (2.2 GB each) |
Submit: `START=0 END=6 jsub < platform/jsub/formal_batch.jsub` (export the variables before; or edit the defaults).  GPU jobs ask for exactly one card (`-gpgpu 1`).

## 3. Job packer (`job_packer.py`)
Runs a manifest one line after another inside one platform job; each T3 line is followed by the test-day evaluation and the `policy_best.pt` export (`post_run.py`); NYC plan lines go through `batch_run.py`.
`done.txt` / `failed.txt` / `packer.log` live in `artifacts/v2_runs/packer/<manifest>_<start>_<end>/`; re-submitting the same slice skips lines in `done.txt` and resumes an interrupted run from its newest checkpoint (`--auto_resume`; `batch_run.py` resumes the same way).

**Meaning of `done.txt` (since the exit-code fix).**  A `t3` line is written there only if `t2_run.py` and `post_run.py` exit 0 **and** `verify_t3.check_line()` returns `OK` (registry exit 0, `train_log_100.csv` with 100 rows, `best_epoch` in the validation history, 20-day CRN file of the best epoch, `policy_best.pt`).  Otherwise the line goes to `failed.txt` as `<line>\trc=<n>\t<reason>` (which step exited non-zero, or which verification item failed).  `plan` lines (`batch_run.py`) always had correct exit codes.
Exit codes: `t2_run.py` = main.py's exit code (killed by signal n: 128+n); `t2_crn.py` / `post_run.py` = 1 on any failure; **`job_packer.py`: 0 all lines done, 2 some line failed, 3 after SIGTERM** (the running child is terminated, the line is logged `INTERRUPTED` in `packer.log`, neither done nor failed; re-submit the slice to resume).  `cpu_t3_batch.jsub` exits with the largest non-zero packer code.
The T3 registry is `artifacts/v2_runs/t2/registry.jsonl` (written by `t2_run.py`).  `artifacts/v2_runs/registry.jsonl` only holds the `plan` lines of `batch_run.py`.

### 3a. Checking a running or finished batch (`verify_t3.py`, read-only)
Copy the script **outside the checkout** (the packer re-starts `tools/` scripts for every line; never change the checkout while a batch runs), then:
```
cp RL_pricing_modified/platform/verify_t3.py $RLP_ROOT/verify_t3.py
python $RLP_ROOT/verify_t3.py --only t3_S1_M2_P0_seed1          # one run first (a few seconds: most of it is main.py --dry_run)
python $RLP_ROOT/verify_t3.py                                   # all lines of platform/manifests/t3_rest.txt   (--start/--end: same slice as the packer, --tsv for a table)
```
Options: `--root` (default `$RLP_ROOT/RL_pricing_modified`), `--manifest`, `--start/--end`, `--only <run names>`, `--tsv`.  It writes nothing (no files, folders or bytecode) and never looks at `done.txt` for its verdict, only to flag **FALSE_DONE** (listed as done, evidence incomplete; exit code 1).  Status: `OK`; `INCOMPLETE` (fewer than 100 epoch logs: still running or crashed, newest checkpoint shown); `FAIL` (finished but evidence missing, reasons listed).
Handling FALSE_DONE (no whole-batch rerun), **only after the job of that slice has ended** (the packer appends to `done.txt`; never edit it while the job runs):
- Training complete (100 epochs) but CRN or export missing: submit a small job running `python tools/post_run.py --setting <S> --market <M> --policy <P> --seed <n> --t3 --w 0.25` (idempotent; exit 1 if it still fails).
- Training crashed part-way: delete that line from the slice's `done.txt`, re-submit the same slice; `--auto_resume` continues from the newest checkpoint and the packer now verifies the line.
The fix itself (this branch `v2/t3-exit-code-fix`) may only be pulled onto the platform after the running T3 batch has ended.

## 4. Send back
`artifacts/v2_runs/t2/registry.jsonl` (T3 runs) and `artifacts/v2_runs/registry.jsonl` (plan lines), per run `results/<scenario>/results/<run>/{train_log_*.csv,runtime_summary.json,validation_log.json}` and the `tests/` folder, `policy_best.pt`.  Columns `epoch_elapsed_seconds`, `cuda_peak_mb`, `peak_rss_mb` give the timing and memory numbers.
