# 第一次上机操作清单（笃学资源池，账号 2025122073）

状态：2026-12-14 起草，2026-12-15 按实测更新（阶段 A、B 和全部计时已跑完，数字见 `TIMING.md`），**所有命令由你在 Moderina 终端和 `ln03` 上执行**。我不登录、不上传、不提交作业。环境 `rlp` 已装好并验证（见《高算平台-笃学资源池使用与环境记录》），本清单从代码和数据上传开始。所有计时和训练作业使用 `before_dispatch` 与目标 B 的 κ̄（预设 `sd_v2e_w025_bdB`，由 `platform/jsub/_common.sh` 里的 `T2_R10=1` 和计划文件里的参数固定）。

## 0. 总体顺序

| 阶段 | 内容 | 传输量 | 作业 |
|---|---|---|---|
| A | 代码、网格场景 S1、静态起点 json、`driver_params_nyc.json` | 约 20 MB | `check_env`、网格 S1×M2 P1.5S 1 个 epoch，分别在 `gpu_old` 和 `common` 上 |
| B | NYC 数据 `nyc_small` 等 | 约 9 GB | NYC-242 P0、`nyc242_sb` P2-K 各 2 个 epoch（`gpu_old`） |

先做 A 再做 B：A 不含任何 NYC 数据，先把环境、代码和计时跑通。第 2 节的数据边界你已在 2026-12-14 确认，B 可以在 A 通过后直接做。

## 1. 在 Moderina 上打包（不上传）

先确认代码已提交并推送（打包取自 `HEAD`，不含 `.git`、结果文件和检查点）。

```bash
cd /home/hustar/Documents/Projects/RL_Pricing/RL_pricing_modified
git status --short | grep -v '^??' ; git log --oneline -1
bash platform/pack_upload.sh
```

脚本把阶段 A 的文件放到 `RL_Pricing/tmp/upload/A/`，列出大小和 `sha256`（`A.sha256`、`B.sha256`），不复制 9 GB 的 B。`git archive` 的压缩包里没有 `.git`，所以脚本同时写了 `COMMIT` 文件，作业登记表里的代码版本取自它。

## 2. 数据边界

**不上传（任何阶段）**：`data_external/`（D1 复现包 `TaxiEmpirics_Data.dta` 等原始数据）、`artifacts/nyc_driver_params/csv/`、`results/`、检查点、`.venv/`、`RL文档数据库/`、`tmp/`、`Claude outputs/`、`reports/`。代码压缩包由 `git archive` 生成，只含已跟踪的 153 个文件（约 13 MB），仓库里没有 `.dta` 或 `data_external`。

| 上传项 | 本机路径 | 平台路径 | 大小 | 是什么 | 状态 |
|---|---|---|---|---|---|
| 代码 | `git archive HEAD` | `~/rlp/RL_pricing_modified/` | 约 13 MB（压缩前同量级） | 仓库已跟踪文件，含 `grid_small_dynamic`（S0 网格需求，5.8 MB）和各预设 json | 可上传 |
| `supply_binding/` | `scenarios/supply_binding` | `~/rlp/scenarios/` | 5.7 MB | 网格场景 S1（合成数据） | 可上传 |
| 静态起点 | `artifacts/v2_runs/r10/static_B/S1_M2_start_*.json` | `~/rlp/artifacts/v2_runs/r10/static_B/` | 几 KB | 本机静态搜索得到的价格和分成，只有数值 | 可上传 |
| `driver_params_nyc.json` | `artifacts/nyc_driver_params/` | `~/rlp/artifacts/nyc_driver_params/` | 14 KB | NYC 司机参数（θ_d、Λ、α 等汇总估计值），文件内引用了 D1 的论文和链接，**不含 D1 的任何观测行**。`driver_params.py` 默认会读它 | 已确认（同上） |
| `nyc_small/` | `RL_pricing_baseline/nyc_small` | `~/rlp/RL_pricing_baseline/` | 8.8 GB（`dd_train.npy`、`dd_test.npy` 各 4.4 GB，其余 7 个小文件） | 上游项目的纽约出租车 OD 需求张量、行程时间、`vp`（NYC-242）。**不是 D1**，来自上游仓库的数据，不含个人司机记录 | 已确认（2026-12-14，只上传到你的个人目录，只用于本项目计算，不对外分发） |
| `nyc_agg30/` | `scenarios/nyc_agg30` | `~/rlp/scenarios/` | 139 MB | 由 `nyc_small` 聚合成 30 区的派生数据 | 已确认（同上） |
| `nyc30_sb/` | `scenarios/nyc30_sb` | `~/rlp/scenarios/` | 40 MB | `nyc_agg30` 的需求×2 版本 | 已确认（同上） |
| `nyc242_sb/` | 平台上由 `make_derived.sh` 从 `nyc_small` 生成 | `~/rlp/scenarios/nyc242_sb/` | 约 2.6 GB（本机同大小） | `nyc_small` 的需求×2、保留收入×2.72 版本 | 平台上由 `make_derived.sh` 生成（已带 `--minutes 2880 --c 2.720471`，只写前 2880 分钟，与本机相同；不带 `--minutes` 会写 10080 分钟、8.8 GB，与本机不一致）；生成约 1 分钟，登录节点可跑；生成后与本机 `sha256` 核对，9 个文件已逐个相同 |

D1 只在本机用于估计司机停工模型，估计出的数值写在 `driver_params_nyc.json` 和各预设里。**平台上不需要 D1 的任何文件**。

## 3. 阶段 A：上传、解包、检查

在 Moderina 上执行（`sftp` 会一次传完，断线可重来）：

```bash
cd /home/hustar/Documents/Projects/RL_Pricing/tmp/upload
sftp chd-hpc <<'EOF'
cd rlp
put A/rlp_code.tar.gz
put A/COMMIT
mkdir artifacts
mkdir artifacts/nyc_driver_params
mkdir artifacts/v2_runs
mkdir artifacts/v2_runs/r10
mkdir artifacts/v2_runs/r10/static_B
put A/artifacts/nyc_driver_params/driver_params_nyc.json artifacts/nyc_driver_params/
put A/artifacts/v2_runs/r10/static_B/*_start_*.json artifacts/v2_runs/r10/static_B/
mkdir artifacts/v2_runs/t3_static
put A/artifacts/v2_runs/t3_static/nyc_sb30.json artifacts/v2_runs/t3_static/
put A/artifacts/v2_runs/t3_static/nyc_orig30.json artifacts/v2_runs/t3_static/
mkdir scenarios
put -r A/scenarios/supply_binding scenarios/
put A.sha256
bye
EOF
```

（`mkdir` 在目录已存在时会报错，忽略即可。）然后登录 `ln03`：

```bash
ssh chd-hpc
source ~/rlp/miniconda3/bin/activate rlp
cd ~/rlp
tar xzf rlp_code.tar.gz && cp COMMIT RL_pricing_modified/COMMIT
sha256sum -c A.sha256 2>&1 | tail -12
```

`A.sha256` 里的路径都相对 `~/rlp/`。**全部 `OK` 才继续**。

环境和代码检查（登录节点没有 GPU，`cuda devices visible: 0` 是预期的；`WARN data ...` 表示阶段 B 的数据还没传）：

```bash
python -m pip check
python RL_pricing_modified/platform/check_env.py
cd RL_pricing_modified && T2_R10=1 python tools/t2_run.py --setting S1 --policy P1.5S --seed 5 --t3 --market M2 --smoke --dry_run | tail -3
```

`pip check` 应显示 `No broken requirements found.`；`check_env.py` 全部 `PASS`（`WARN` 允许）；`--dry_run` 不训练，只检查参数和路径，应无报错。把这三条的输出完整贴回给我。

## 4. 阶段 A 的计时作业（先 GPU 再 CPU，一次一个）

**命名与环境**：计时运行一律用 `timing_` 前缀，不与正式的 `t10_*` 混用。`tools/t2_run.py` 读环境变量 `T2_PFX`：`T2_PFX=timing` 时网格运行名为 `timing_S1_M2_P1.5S_seed<n>`；NYC 计划文件里的运行名本来就是 `timing_*`。同名运行的检查点已存在时 `t2_run.py` 会拒绝启动（换种子或先移走旧结果），旧计时结果已移到 `~/rlp/timing_archive/`。非登录 shell 的 `ssh chd-hpc '命令'` 找不到 `jsub`、`jjobs`，要用 `ssh chd-hpc 'bash -l'`。

作业脚本（都在 `platform/jsub/`）：

| 脚本 | 队列和资源 | 内容 |
|---|---|---|
| `timing_gpu.jsub` | `gpu_old`，1 卡，8 核 | 网格 smoke；NYC-242 P0、`nyc242_sb` P2-K、`nyc30_sb` P2-K 各 2 个 epoch（计划 `nyc_timing_gpu.json`） |
| `timing_gpu2.jsub` | `gpu_old`，1 卡，8 核 | `nyc242_sb` 和 `nyc30_sb` 逐区 P2 各 2 个 epoch（计划 `nyc_timing_gpu2.json`） |
| `timing_cpu.jsub` | `common`，16 核 | 网格 smoke 的 5 线程和 16 线程各一次 |
| `timing_cpu_full.jsub` | `common`，60 核（`span[hosts=1]`） | 12 个网格进程同时跑，各 5 线程，种子 101–112 |

先看队列限制和你的额度（命令只查询）：

```bash
jqueues -l gpu_old | grep -E "DEFAULT|LIMITS|RUN|PEND" ; jlimits -n -u "$USER" -q gpu_old ; jlimits -n -u "$USER" -q common
jsub -h 2>&1 | head -30
```

确认 `#JSUB -J`（作业名）、`-q`、`-n`、`-gpgpu 1`、`-o`、`-e` 在 `jsub -h` 里都存在；`-J` 如果不存在，把它从 `platform/jsub/*.jsub` 里删掉即可，不影响其他项。

**作业 1：`gpu_old`，1 张卡，8 核。**内容：`check_env`、网格 S1×M2 P1.5S 1 个 epoch（`--smoke`）、`timing_report.py`；若阶段 B 数据已在，再加 NYC-242 P0 与 `nyc242_sb` P2-K 各 2 个 epoch。实测整个作业（含 NYC 三个运行）58 分钟 53 秒，只含网格部分约 1 分钟。

```bash
cd ~/rlp
jsub < RL_pricing_modified/platform/jsub/timing_gpu.jsub
jjobs -u "$USER"            # 记下作业号；PEND 等待，RUN 运行，DONE 正常结束，EXIT 异常结束
jjobs -l <作业号>
tail -f timing_gpu.<作业号>.out
```

**作业 2：`common`，16 核。**内容：`check_env`、同一个网格 smoke 运行两次（5 线程 = 生产设定，16 线程），`timing_report.py`。NYC 两个例子在 CPU 上本机实测每 epoch 80–95 分钟，脚本默认不跑（`NYC_CPU=0`），除非你要核对平台 CPU 的速度才改成 1。

```bash
jsub < RL_pricing_modified/platform/jsub/timing_cpu.jsub
jjobs -u "$USER"
tail -f timing_cpu.<作业号>.out
```

两个作业都会把 `timing_report.py` 的输出打在 `.out` 末尾。提交后断开 SSH 不会取消作业。想终止才用 `jctrl kill <作业号>`（已用资源仍计费）。

## 5. 阶段 B：NYC 数据（A 全部通过、数据边界确认之后）

```bash
cd /home/hustar/Documents/Projects/RL_Pricing
sftp chd-hpc <<'EOF'
cd rlp
mkdir RL_pricing_baseline
put -r RL_pricing_baseline/nyc_small RL_pricing_baseline/
put -r scenarios/nyc_agg30 scenarios/
put -r scenarios/nyc30_sb scenarios/
bye
EOF
```

（9 GB，传输时间取决于校园网速度；`sftp` 会重传中断的文件，可分多次执行。）然后在 `ln03` 上核对校验和并生成 `nyc242_sb`：

```bash
ssh chd-hpc
source ~/rlp/miniconda3/bin/activate rlp
cd ~/rlp && sha256sum -c B.sha256                # B.sha256 在 Moderina 的 tmp/upload/ 下，同样用 sftp 的 put 传到 ~/rlp
bash RL_pricing_modified/platform/make_derived.sh ~/rlp      # 生成 scenarios/nyc242_sb（2880 分钟，约 2.6 GB，约 1 分钟），再对照本机校验和
```

随后重新提交 `timing_gpu.jsub`（现在会多跑 NYC 三个例子）。注意网格 smoke 的运行名在检查点已存在时会被拒绝（无害，约 4 秒）。如果不想重复网格部分，可以只提交 `batch_run`：

```bash
cd ~/rlp/RL_pricing_modified && python tools/batch_run.py platform/plans/nyc_timing_gpu.json --registry ~/rlp/artifacts/v2_runs/registry.jsonl
```

**这条命令不要在登录节点直接跑**，放进 `jsub` 脚本。

## 6. 跑完后请贴回给我

1. 第 3 节三条命令的输出（`pip check`、`check_env.py`、`--dry_run`）。
2. 每个作业的 `.out` 末尾 `timing_report.py` 的全部输出（含：主机名、Python、torch/CUDA 版本、GPU 型号和显存、驱动版本、CPU 型号和核数、每个 smoke/timing 运行的 epoch 数、平均每 epoch 秒数、最大每 epoch 秒数、`cuda_peak_MB`、`rss_peak_MB`）。
3. `jjobs -l <作业号>` 的资源用量（排队时间、运行时间、CPU 时间、内存峰值）。
4. 异常情况：`.err` 文件的最后 30 行。

我据此给出：网格训练放 `common` 还是 `gpu_old`，全部 T3 重跑（约 130 次）和 NYC T8/T9 的实际墙钟时间与费用。

## 7. 费用提示

`common` 0.04 元/核·小时，`gpu_old` 0.80 元/卡·小时（精确到秒）。作业 1 约 0.2 元，作业 2 约 0.2–0.5 元，阶段 B 的 NYC 计时最多几元，任何计时作业都远低于 10 元。存储每账号 2 TB 免费（BeeGFS 的 `beegfs-ctl --getquota --uid $(id -u)` 显示硬限制为 unlimited，已用量见该命令）。实测：作业 1 不到 0.02 元，作业 2 约 0.01 元，三个 NYC 运行的 GPU 作业约 0.8 元，满载 CPU 作业约 0.03 元，逐区 P2 作业约 0.22 元。全部实测数字和 100 个 epoch 的墙钟、费用估算见 `TIMING.md`。
