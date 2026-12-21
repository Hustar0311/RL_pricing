# 第二十轮：平台清理前的取回与核对（计划文件）

日期 2026-12-21。训练阶段已收尾（第十一至十九轮）。本计划**只盘点、抽权重、取回、核对**；**不删除平台上的任何文件**。删除清单（`platform/plans/CLEANUP_LIST.md`）最后由我写，等用户确认后再由 FIRST_RUN 执行。约束照旧：只按作业号停自己的作业；不 force push；本机只跑 30 分钟以内的任务；D1 原始数据不离开本机；FIRST_RUN 只提交用户在 FIRST_RUN 会话确认过的作业。

## 0. 本计划的新文件（都在算法分支 `v2/decoupled-share-scalable`）

| 文件 | 作用 |
|---|---|
| `platform/inventory_r20.py` | 平台上只读盘点，写 TSV（路径、大小、mtime、≤300 MB 的文件带 sha256） |
| `tools/r20_compare.py` | 本机比对盘点与已取回文件，写报告和取回清单 |
| `tools/extract_weights.py` | 从完整/轻量检查点抽 `weights_epoch<N>.pt` + `.json`（actor、actor_target、critic、critic_target、kappa、contract；无回放、优化器、环境、RNG） |
| `joint_checkpoint.py`（小改） | `load_checkpoint(training=False)` 先找 `joint_checkpoint_<N>.pt`，再找 `weights_epoch<N>.pt`，再找 `policy_best.pt` / `policy_epoch<N>.pt`；训练路径不变 |
| `platform/jsub/cpu_r20_extract.jsub` | common 队列抽权重作业（扫描 `results/` 和 `timing_archive/` 下所有 `joint_checkpoint_*.pt`，输出到 `~/rlp/weights_r20/`，已有输出的跳过） |
| `platform/jsub/gpu_r20_env.jsub`、`platform/env_record_r20.sh` | 环境记录（conda env export、pip freeze、nvidia-smi、module list、torch/CUDA），输出到 `~/rlp/env_record/` |

测试：`tests/test_round20_extract.py`（完整和轻量检查点各一个：抽出的 actor / target / critic 张量与原检查点逐元素相同；删除检查点后 `load_checkpoint(training=False)` 能从 `weights_epoch<N>.pt` 加载）；全部测试 154 通过。抽取脚本用 `torch.load(mmap=True)`，回放缓冲区不进内存；仓库目录必须在 `sys.path`（完整检查点里 pickle 了 `sim.py` 的类），脚本已处理。

## 1. 阶段 0 + 1：同步代码、只读盘点（不花钱）

1. 平台代码同步到本计划提交的 HEAD（用惯例的 `pack_upload.sh` → sftp → 解包 → 写 `COMMIT`；只覆盖代码，不动 `results/`、`artifacts/`、`tmp/`）。
2. 登录节点上只读运行（`nice -n 19 ionice -c3`）：
   ```bash
   cd ~/rlp/RL_pricing_modified && export RLP_ROOT=$HOME/rlp
   nice -n 19 python3 platform/inventory_r20.py --out $RLP_ROOT/tmp/inventory_r20.tsv
   ```
   遍历 `~/rlp`（剪掉 miniconda3、scenarios、RL_pricing_baseline、`.git`、`__pycache__`、`tmp/up*`，后者按目录记总大小）和 `$HOME` 下深度 ≤ 3 的 `.out/.err/.jsub/.sh/.txt/.log`。不删除、不改动任何文件，只写 `inventory_r20.tsv` 和 `.summary.txt`。若耗时超过 15 分钟，说明后停下。
3. 取回 `inventory_r20.tsv`（几十 MB 以内）和 `.summary.txt` 到 `artifacts/platform_retrieved/_inventory/`，通知我。

## 2. 阶段 2：本机比对（我做）

```bash
python tools/r20_compare.py --inventory artifacts/platform_retrieved/_inventory/inventory_r20.tsv --out_dir artifacts/platform_retrieved/_inventory
```
产出 `inventory_report.md`（类别汇总、每个运行的完整/轻量检查点/policy/weights/CRN/log 数量、只在平台上有的文件、完整检查点清单、`timing_archive` 一节）、`retrieve_list.txt`、`retrieve_size.txt`。静态搜索 cell 的全部候选评估文件按 `artifacts/v2_runs/**`（含 `*_cache.json`、`constgrid`、`near`、`start_*`）与本机逐个比对。

## 3. 阶段 3：抽权重 + 环境记录（common / gpu_old 作业，需用户确认）

盘点结果（2026-12-21，`inventory_r20.tsv`，49,829 个文件、318.24 GB）：完整检查点 **416 个、302.1 GB**（`results/` 413 个 247.5 GB，`timing_archive` 3 个 54.6 GB）；轻量检查点 18 个（1.05 GB，含 d19a/b/c 的第 30 轮）；其中 ≥1 GB 的 24 个共 157 GB（g17 一个 60.1 GB，`timing_archive` 的 nyc242 orig p0 一个 42.2 GB，两个 12.1 GB，d18a/b/c 各 4 个约 1.5 GB，t17 若干 1.5 GB），其余为 0.3–0.4 GB 的网格检查点。合计约 436 个检查点要抽。

- **时长**：每个检查点要读一遍算 sha256（共约 303 GB），加载用 mmap 只读权重；按 0.5–1 GB/s 约 10–25 分钟，最慢不超过 1 小时。
- **费用**：20 核 × 0.04 元/核·h × 0.5 h ≈ **0.4 元**；**上限 2 元**（超过 1 小时我会让 FIRST_RUN 报告后停）。`gpu_r20_env` 约 0.02 元。合计 < 2.1 元。
- **输出体积**：每个 `weights_epoch<N>.pt` 约 3–16 MB，436 个合计约 2–4 GB，保存在 `~/rlp/weights_r20/`，之后随阶段 4 取回（取回前我会先报总大小，超过 5 GB 先停）。

- `cpu_r20_extract`（`common`，20 核）：对每个 `joint_checkpoint_*.pt` 写 `weights_epoch<N>.pt/.json` 到 `~/rlp/weights_r20/<相对 ~/rlp 的路径>/`。作业末尾打印个数和总大小。失败的检查点打印 `FAIL` 并以非 0 退出；已成功的不重做。
- `gpu_r20_env`（`gpu_old`，约 1 分钟，≈0.02 元）：写 `~/rlp/env_record/`。
- 预期 `weights` 文件（每个约 4–6 MB，含 critic 和两个 target；P1S3 含 kappa）。作业不删除任何东西。

## 4. 阶段 4：取回

取回集合 = `retrieve_list.txt`（需要且本机缺或 sha256 / 大小不一致的文件）+ `weights_r20/` + `env_record/`。规则：日志类、CRN、`policy_best.pt` / `policy_epoch*.pt`、`weights_epoch*`、轻量检查点（≤150 MB）、静态 cell 和 `*_cache.json`、registry / packer、`.out/.err`、jsub 脚本、`COMMIT`、`timing_archive` 里除完整检查点、回放、>300 MB 之外的全部文件。**不取回**：完整检查点、`memory_*.pickle`、`actor_*` / `critic_*` 转储、`tmp/`（含 `up17`、`up18`）、已核对的取回压缩包。

1. **先报告 `retrieve_size.txt` 的总大小，超过 5 GB 先停下说明**。
2. 在平台上 `tar -czf ~/rlp/tmp/r20_<批次>.tgz -T <清单>` 分批（日志批、静态批、weights 批、timing 批、env 批），同时 `sha256sum`；sftp 取回；本机核对 sha256 一致后解到 `artifacts/platform_retrieved/<批次名>/`（按原相对路径）。
3. 取回后通知我。不删除压缩包，也不删除平台上的任何文件。

## 5. 阶段 5：核对与删除清单（我做，不执行删除）

- 每个运行至少有 train_log、validation_log、metadata、CRN 文件和一份可加载的策略权重（`policy_best.pt` 或 `weights_epoch<N>.pt`）。
- 第十九轮 d19a / d19b / d19c 的第 30 轮权重复现 `t19_summary.md` 里的第 30 轮 CRN 利润：本机 CPU，`tools/t2_crn.py … --epochs 30 --extra "--crn_days 1 --eval_tag r20v"`（1 个测试日，先量时间，超过 30 分钟就改在 gpu_old 上做并另报费用），误差 < 0.1% 才算通过。
- 写 `platform/plans/CLEANUP_LIST.md`：路径、大小、可删理由、本机保留物（或“本机有原件”）；`timing_archive` 单独一节。汇报盘点结论、取回数量和大小、核对结果、删除清单总大小。

## 6. 风险与边界

- 盘点和取回只读；抽权重作业只在 `~/rlp/weights_r20/` 写新文件。
- 完整检查点用 mmap 读取；若平台 torch 不支持 mmap，脚本退回普通 `torch.load`（需要 ≈ 检查点体积的内存，common 节点 256 GB 足够）。
- `weights_epoch<N>.pt` 不含优化器和回放，不能续训；这与项目约定（不再续训）一致。
- 作业失败时不自行重提，先报告我。

## 7. 盘点结论（阶段 2）

- 取回集合（需要且本机缺或不一致）：**550 个文件，1.081 GB**（`artifacts/v2_runs` 229 个：4 个 `*_cache.json`、9 个其他、216 个日志；`RL_pricing_modified/results` 58 个，含 d19a/b/c 第 30 轮及其他轻量检查点；120 个作业 `.out/.err`；`timing_archive` 36 个 0.12 GB）。加上 `weights_r20/` 和 `env_record/` 后再报总大小。
- `train_log_<N>.csv` 与 `training_diagnostics_<N>.json` 是逐轮累计文件，每个目录只取最后一个（其余 40,594 个共 0.77 GB 不取）。
- 4 个大小不一致的文件（`artifacts/v2_runs/t2/deleted_manifest.txt` 和 3 个运行 `.log`）平台版本较新，取回时先把本机副本另存为 `*.local` 再覆盖。
- 已有的 211 个 `policy_best.pt` 和 214 个 CRN 文件在本机均已存在且大小 / sha256 一致。
