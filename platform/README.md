# Platform timing jobs (NYC-242, original and derived scenario)

Nothing here submits a job; you run the commands.  Branch `v2/decoupled-share-scalable`.

1. **Code and environment.** `git clone https://github.com/Hustar0311/RL_pricing.git <ROOT>/RL_pricing_modified && cd <ROOT>/RL_pricing_modified && git checkout v2/decoupled-share-scalable`, then
   `bash platform/setup_env.sh <ROOT>` (Python 3.8, torch 2.4.1 with the cluster's CUDA wheel, numpy 1.24.3, scipy 1.10.1, pandas 2.0.3).
2. **Data.** Required layout: `<ROOT>/RL_pricing_baseline/nyc_small/` (9.4 GB, checksums in `RL文档数据库/40-代码与工具/算力平台上机说明.md`), `<ROOT>/artifacts/`, `<ROOT>/tmp/`.
   Derived scenario: `bash platform/make_derived.sh <ROOT>` writes `<ROOT>/scenarios/nyc242_sb/` (demand x 2, reserve incomes x 2.72, K=4 group file).
3. **SLURM fields to edit** in `slurm/train_array.sbatch`: `--partition`, `--gres`, `--cpus-per-task` (>= 8), `--mem` (24-48 GB), `--time`, `module load`, venv path, `RLP_ROOT`.
4. **Check first (no training):** `python tools/batch_run.py platform/plans/nyc_timing.json --dry_run`.
5. **Submit:** `RLP_ROOT=<ROOT> sbatch --array=0-2 slurm/train_array.sbatch platform/plans/nyc_timing.json` (3 jobs: original NYC-242 P0, derived P1.5, derived P2 with K=4 groups; 2 epochs each, GPU).
6. **What to send back:** `<ROOT>/artifacts/v2_runs/registry.jsonl`, and per job `results/<scenario>/results/<run>/train_log_2.csv` (columns `epoch_elapsed_seconds`, `cuda_peak_mb`, `peak_rss_mb`) and `runtime_summary.json`.
   One epoch of NYC is one week of demand (10 080 minutes); local CPU smoke runs used truncated days (see the round-7 report), so the platform numbers are the first full-epoch times.

Notes: the preset `configs/driver_model_v2e_draft.json` is a draft (the round-7 gradient check has not been signed off), the jobs therefore pass `--allow_draft_driver_params` and `--run_class smoke`.
A killed job resumes from its newest checkpoint when re-submitted; finished jobs are skipped.
