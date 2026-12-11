# Platform job package (school cluster, Jhinno UniScheduler)  — nothing here has been submitted

Branch `v2/decoupled-share-scalable`.  The cluster facts below are the platform's own (Appendix A of the round-8 task book); the job scripts are templates to edit once.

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
`done.txt` / `failed.txt` / `packer.log` live in `artifacts/v2_runs/packer/<manifest>_<start>_<end>/`; re-submitting the same slice skips finished lines and resumes an interrupted run from its newest checkpoint (`--auto_resume`; `batch_run.py` resumes the same way).  Exit code 2 if any line failed.

## 4. Send back
`artifacts/v2_runs/registry.jsonl`, per run `results/<scenario>/results/<run>/{train_log_*.csv,runtime_summary.json,validation_log.json}` and the `tests/` folder, `policy_best.pt`.  Columns `epoch_elapsed_seconds`, `cuda_peak_mb`, `peak_rss_mb` give the timing and memory numbers.
