# R17_PLAN：NYC 第一步（静态搜索、门槛运行、nyc30_sb 上只调价对固定分成的 RL）

状态：**方案，等用户确认**。确认后整份交给 FIRST_RUN（fork）会话提交；本会话不登录平台、不提交作业。批 C 在批 A 的 `sb30` 作业和批 B 通过后**另行确认**再提交。
脚本由 `python platform/make_plans_r17.py` 生成（作业在 `platform/jsub/*_t17_*.jsub`，门槛计划在 `platform/plans/t17_gate.json`，清单在 `platform/manifests/t17_c_s{1,2,3}.txt`）。单价：`common` 0.04 元/核·小时，`gpu_old` 0.8 元/卡·小时。

## 0. 总表

| 批 | 作业 | 资源 | 内容 | 墙钟 | 费用 |
|---|---|---|---|---|---|
| A 静态 | `cpu_t17_static_sb242` | common 60 核 | nyc242_sb 协议 v2 全量（cell `sb_M2`）+ 近优 s 扫描 | 6–7.5 h | ≈ 18 元 |
| | `cpu_t17_static_sb30` | common 60 核 | nyc30_sb 协议 v2 全量（`sb30_M2`）+ 近优 s 扫描 | 1.6–2 h | ≈ 4.8 元 |
| | `cpu_t17_static_orig` | common 60 核 | nyc242 原场景只定价（`orig_M0`：常数价 + 四时段价，s = 0.75） | 0.7–1 h | ≈ 2.4 元 |
| B 门槛 | `gpu_t17_gate` | gpu_old 1 卡 | nyc30_sb P0、nyc30_sb P1S3、nyc242_sb P1S3 各 12 epoch（只测资源） | ≈ 2.7 h | ≈ 2.2 元 |
| C RL（A 的 sb30 与 B 通过后另行确认） | `gpu_t17_c_s1 … s3` | gpu_old 各 1 卡 | nyc30_sb：卡 k 先跑 P0 种子 k，再跑 P1S3 种子 k，各 100 epoch | ≈ 7.8 h | 每卡 ≈ 6.2 元，共 ≈ 18.7 元 |
| 合计 | 3 + 1 + 3 = 7 个作业 | | | A、B 同时提交；C 在约 2.5 h 后起，整体约 10.5 h（sb242 最长，约 7.5 h） | **≈ 46 元**（A 25.2 + B 2.2 + C 18.7），未超过 50 元 |

并发：A、B 共 4 个作业同时运行（≤ 10，不排队）；C 的 3 个作业提交时 A 的 `sb30`、`orig` 已结束，仍 ≤ 10。每卡 1 个作业，3 张卡 + 门槛 1 张卡，不超过平台已验证的卡数（第十一轮方案用 4–7 张）。

## 1. 第 0 节检查（项目搬到 `/home/hustar/Projects/RL_Pricing`）

- `grep -rn "Documents/Projects"`（`platform/`、`tools/`、`configs/`、`tests/`、`*.sh`）：**0 处**。工作树里已有的 10 处改动（`AGENTS.md`、4 个 `configs/driver_model_v2e_w025_bd*.json` 的 `note` 字段、`configs/t3_plan.json`、`platform/FIRST_RUN.md`、`platform/pack_upload.sh`、`tools/launch.sh`、`tools/t2_eval.py` 的结果目录键）逐个核对，**全部只是路径字符串替换**，已单独提交（`7e49ec6`）。预设文件只改了 `note` 说明文字，没有改任何参数；它们的 `sha256` 因此变了，之后新运行登记表里的 `preset_file_sha256` 会和旧运行不同，数值内容相同。
- `.venv/bin/*` shebang 指向新路径，`pytest`（143 通过、1 跳过）和 `python -c "import torch"`（2.4.1+cpu）正常。
- `pack_upload.sh` 正常打包（6.5 s；A 包 149 MB，B 的 `nyc_small` 8.8 GB 原地校验，不复制）。
- 场景 `scenario.json` 里的 `source` / `output_root` 是记录字段，保留旧路径不改。
- 本机历史结果目录名里含旧路径（如 `_home_hustar_Documents_Projects_RL_Pricing_scenarios_supply_binding`），`tools/t2_eval.py` 的 `S1` 键已改成新路径写法；平台上的结果目录名不受影响（平台用相对路径 `.._scenarios_*`）。

## 2. 批 A：静态搜索（核对结果）

三个作业与第十一轮 `cpu_t11_static_*` 完全相同的命令（`tools/r10_proto.py --nyc {sb,sb30,orig}`），新名 `cpu_t17_static_*`。`orig30` 本轮不需要，去掉了；`sb`、`sb30` 作业末尾追加 `tools/r14_u1.py near --nyc …`（本轮新增 `--nyc` 选项：常数解的近优 s 区间，(p*, s* ± 0.1，步长 0.025)，10 个测试日，各 9 个 s、共 90 次模拟，约 5 分钟）。核对口径：

- **协议 v2**：3 组 × 8 个搜索日、3 个搜索种子、0.025 细网格、按 24 日均值选解——`r10_proto.py` 的 NYC 分支与网格场景共用同一搜索函数（只换场景、`MINUTES = 2880`、测试日 = 种子 201–210）。
- **测试**：10 个 CRN 测试日，种子 201–210。
- **κ̄**：`--nyc` 读 `sd_v2e_w025_bdB`。nyc30_sb 的 κ̄ = 0.4441、nyc242_sb 的 κ̄ = −0.1005 是在 legacy 顺序下标定的；**第九轮已用 before_dispatch 核对**（`artifacts/v2_runs/r9_gate/kappa_bd_nyc.json`）：在线车数相对目标 nyc30_sb +0.012%（1260.35 / 1260.20）、nyc242_sb +0.06%（1208.18 / 1207.44），偏差均 < 1%，**不重标定**。`nyc242`（原场景）κ̄ = 0.3（第九轮已按目标重标定）。
- **每格输出**：`sb_M2.json`、`sb30_M2.json`、`orig_M0.json` 含利润、司机总收入、司机时薪、订单、乘客剩余、在线车数（每个测试日一个值），以及 3 个搜索种子候选（`const_search`、`b_search`，U1 候选间差异由 `tools/r14_u1.py spread` 算）。
- **耗时核对**：与第十一轮方案（6–7.5 h、1.6–2 h、1 h）一致，**差异 < 30%**（`orig30` 去掉后 `orig` 作业改用 60 个进程，约 0.7 h）。估算假设平台每核速度 ≈ 本机，实测网格在平台上约比本机快 1.3–1.6 倍，实际可能更短。内存：nyc242_sb 每进程约 2.2 GB，60 进程约 130 GB，节点 256 GB 够。
- 这三个 NYC cell 此前没有在平台上跑过（平台与本机都没有 `proto2_nyc`）；作业用 `--cache`，重新提交同一脚本会从缓存继续。提交前请 FIRST_RUN 检查平台上有没有 `~/rlp/artifacts/v2_runs/r10/proto2_nyc/`：有的话列出内容、不要覆盖，先告诉我。

## 3. 批 B：门槛运行（`gpu_t17_gate`，1 张卡）

按计划文件 `t17_gate.json` 顺序跑三个运行（前缀 `g17`，12 epoch，验证 8 天，检查点每 6 epoch，只测资源）：`gate_N30_M2_P0`、`gate_N30_M2_P1S3`、`gate_N242_M2_P1S3`。**热启动只用于测资源**：协议 v2 的 NYC 起点要等批 A，所以这里用 `tools/r17_gate_start.py` 写的 4 个小文件（`artifacts/v2_runs/r17/gate_start/`，价格取 legacy NYC 静态搜索（`artifacts/v2_runs/t3_static/nyc_sb*.json`）的常数价 1.175，分成 0.3，P0 起点分成 0.75），`pack_upload.sh` 已加入上传集。利润不看。

- 取数：每轮耗时（`train_log_12.csv`、`artifacts/v2_runs/t2/g17*.log`）、峰值内存与显存（登记表 / `train_log` 的 `peak_rss_mb`、`cuda_peak_mb`）、检查点体积、验证 8 天耗时。
- **判据**（同第十一轮）：节点内存足够；稳态每轮耗时 ≤ 计时值的 1.3 倍（`platform/TIMING.md`：nyc30_sb 约 70 s，nyc242_sb 约 340–350 s）；检查点总占用估算 ≤ 1 TB。
- 估算：nyc30_sb 每个约 25 分钟（12 × 70 s + 验证 5 min + CRN 6 min），nyc242_sb 约 110 分钟（12 × 340 s + 验证 18.5 min + CRN 23 min）。

## 4. 批 C：nyc30_sb 上的 RL（只调价对固定分成）

- 3 张卡，卡 k 的清单 `t17_c_sk.txt` = `t3 N30 M2 P0 k` 然后 `t3 N30 M2 P1S3 k`；一个种子的 P0 与 P1S3 在同一张卡上连续跑，配对比较时硬件相同。（用户建议 2 张卡各 3 个运行；改成 3 张卡各 2 个运行，**费用相同，墙钟从约 11.7 h 缩到约 7.8 h**；要 2 张卡的话把清单合并即可。）
- 前缀 `t17`；热启动 `r10/proto2_nyc`：P0 从 `sb30_M2_start_P0.json`（任务 A 的 P0 价格，四时段则四时段）起步，P1S3 从 `sb30_M2_start_P1.json`（常数解）起步，分成学习率 ×0.1、残差界 ±0.2、`--residual_zero_init`、`--log_action_stats`、P1S3 的 `kappa_lr` 0.0003（与小场景 P1S3 相同）。
- 超参数同 t11 网格：100 epoch，验证 8 天（种子 301–308），每 5 个 epoch 验证一次，检查点每 5 个 epoch 存一次（须整除验证间隔，见 main.py 校验；曾误设 10 导致 `--val_every 5` 被拒，第十七轮提交前已修正）（NYC 的检查点含 10 个 epoch 回放，保留 2 个），10 个 CRN 测试日（201–210）。
- 单个运行耗时（保守）：训练 100 × 70 s × 1.1 = 2.1 h；验证 8 × 37 s = 5 min × 20 次 = 1.7 h；CRN 10 天 + 导出 0.1 h；合计 **3.9 h**。每卡 2 个运行 7.8 h，**共 23.4 卡·小时 ≈ 18.7 元**。你的估算 15 元按每 10 个 epoch 验证一次（3.1 h/运行）；按你写的“每 5 个 epoch 验证”算是 18.7 元，改成每 10 个 epoch 省约 3.8 元，分辨率减半。**默认按每 5 个 epoch（你的要求）**。
- 检查点：每个运行保留 2 个完整检查点，约 1.3 GB × 2；6 个运行 ≈ 16 GB，远小于限额。
- **依赖**：A 的 `cpu_t17_static_sb30` 完成并取回起点文件、B 的门槛通过之后才提交。

## 5. 输出与取回

- 取回规则沿用：只取 `policy_best.pt`、CRN 测试文件、日志、登记表和静态 JSON，完整检查点留在平台。命令：A 完成后 `retrieval.py --prefix t17 --include-static`；B 完成后 `retrieval.py --prefix g17`（本轮 `retrieval.py` 新增：12 epoch 的 `train_log_12.csv` / `training_diagnostics_12.json` 和 `artifacts/v2_runs/t2/<前缀>_*.log` 也取）。
- 正式运行前检查平台上有没有同名目录：`results/**/*t17*`、`results/**/*g17*`、`artifacts/v2_runs/r17/`、`artifacts/v2_runs/r10/proto2_nyc/`。
- CRN 测试文件本轮新增字段：`driver_income`、`consumer_surplus`、`revenue`、`online_vehicle_hours`，以及 NYC 运行的 `price_zone_period`（各区在 4 个时段的平均价格，用于区间价格差异）。都是追加字段，已有运行的读取不受影响。
- 汇总：`python tools/t17_summary.py` → `artifacts/v2_runs/r11/t17_summary.md`：静态三格（P0 / 常数 / (b) 的五项指标、P1 − P0、(b) − P0、近优 s 区间、U1 噪声）；RL 每个种子的 CRN 利润、最优 epoch、验证曲线；P1 − P0（RL 与静态）；RL − 同类静态；区间价格差异（各时段区间价格标准差、价格最高 / 最低 5 区）；三方分配；第二步判定。

## 6. 第二步判定（写在报告里，由你决定是否做）

nyc30_sb 上 RL P0 比静态 P0 高 ≥ 1%，且 3 个种子中至少 2 个的配对 CI 不含 0 → 建议第二步在 nyc242_sb 上跑 RL P0 / P1S3（各 2 个种子，约 30 元；批 B 的 nyc242_sb 门槛数字用来核算）；否则建议第二步只用静态口径。

## 7. 代码改动与测试

- `tools/r14_u1.py near --nyc {sb,sb30}`；`tools/r17_gate_start.py`；`platform/make_plans_r17.py`；`tools/t17_summary.py`；`platform/retrieval.py`（上述两项）；`platform/pack_upload.sh`（上传 `gate_start`）。
- `evaluation.py` / `joint_training.py` / `main.py` / `tools/t2_run.py`：CRN 测试文件追加字段与 `--crn_zone_detail`（只在 NYC 运行里由 `t2_run.py` 加上；默认关闭，已有运行的参数与输出不变，仅 CRN JSON 多几个键）。
- 测试：`tests/test_round17_plans.py`（NYC RL 的 P0 / P1S3 参数、热启动文件名、验证 / CRN 设置、计划文件）；全部测试通过；本机做了 `--crn_zone_detail` 的端到端检查（小场景 5 epoch + 20 个 CRN 日），产物已按清单删除；NYC 静态搜索做了微缩运行（`R10_PROTO_TINY`，见回复）。
