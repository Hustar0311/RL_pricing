# 第二十轮：平台删除清单（只是清单，**尚未删除任何东西**）

日期 2026-12-21。依据：平台盘点 `inventory_r20.tsv`（49,829 个文件，318.24 GB，`artifacts/platform_retrieved/_inventory/`）、取回批次 `r20_static / r20_results / r20_timing / r20_misc / r20_weights / r20_env`（sha256 与平台一致）、本机核对结果（`run_check.md`）。逐文件路径清单在 `artifacts/platform_retrieved/_inventory/cleanup/<类别>.txt`（路径相对 `~/rlp`，制表符后为字节数）。执行前由 FIRST_RUN 再核对一次路径存在、大小一致，并写自己的执行清单。

## 本机核对结论（删除的前提）

- 233 个有检查点或策略权重的运行（`results` 228、`timing_archive` 5）：**每个运行本机都有可加载权重**（`weights_epoch<N>.pt` 或 `policy_best.pt`）、最后一轮 train_log、metadata；validation_log 214/214、CRN 文件 211/211 本机都有。
- 抽取的 434 个 `weights_epoch<N>.pt` 与 434 个完整/轻量检查点一一对应，平台作业 0 个失败。
- **第十九轮第 30 轮权重复现 CRN**（本机 CPU，测试日 201，1 个日，每个约 2 分钟；用的是取回的 `weights_epoch30.pt`）：d19a 331,913.269 对原 331,913.257；d19b 1,074,989.879 对 1,074,989.928；d19c 1,473,174.656 对 1,473,174.672；相对误差都在 5×10⁻⁸ 以内（阈值 0.1%），订单数和分成逐位相同。

## 可删（按类别，合计约 316 GB，占平台 99%）

| 类别 | 文件数 | 大小 GB | 为什么可以删 | 本机保留物 | 备注 |
|---|---|---|---|---|---|
| A 完整检查点（`results/**/joint_checkpoint_*.pt`，>150 MB） | 413 | 247.55 | 本项目不再续训；回放、优化器、环境只用于续训 | 对应的 `weights_epoch<N>.pt` + `.json`（`r20_weights`，含 sha256 和形状）、`policy_best.pt`、全部日志和 CRN | 含 g17（60.1 GB）和 d18a/b/c 的第 29、30 轮各一对 |
| C 优化器转储（`models/**/{actor,critic,kappa}_optim_<N>.pkl`） | 1,410 | 3.85 | 只含优化器状态，评估不需要 | 无需 | |
| E 逐轮累计日志（`train_log_<N>.csv`、`training_diagnostics_<N>.json`，非最后一轮） | 40,594 | 0.77 | 每个文件包含此前所有轮，最后一个已取回 | 每个目录最后一个 | |
| G 平台上的取回压缩包 `tmp/*.tgz`（旧批次 19 个 0.69 GB，另有本轮 `tmp/r20_*.tgz` 约 2.9 GB 和 `r20_tgz.sha256`） | 19 + 6 | 约 3.6 | 已取回、解压并核对 sha256 | 本机 `artifacts/platform_retrieved/` | 本轮 6 个压缩包不在盘点里，由 FIRST_RUN 现场列 |
| `tmp/up14`–`tmp/up24`（上传目录，11 个） | 11 | 1.44 | 本机有原件，sha256 可比 | 本机 `tmp/upload` 和仓库 | 盘点里按目录计，执行前由 FIRST_RUN 对 sha256 |

## 需要你决定

1. **D 逐轮权重 `.pkl`**（2,700 个，4.0 GB）：2026-12-21 已取回到 `artifacts/platform_retrieved/r20_pkl/`（sha256 与平台一致，2,700 个文件大小逐个与盘点相同，随机 4 个能加载为 state_dict）。**现在可以删**，清单 `cleanup/D_per_epoch_weight_pkl.txt`；你确认后并入 A、C 类一起删。
2. **B `timing_archive`（54.9 GB）**：只列其中 3 个完整检查点（54.58 GB：nyc242 orig p0 一个 42.2 GB、两个 12.1 GB，清单 `cleanup/B_timing_archive_full_ckpt.txt`），权重已抽（`r20_weights/weights_r20/timing_archive/...`）。该目录里的日志、`results_tree` 其余文件（约 0.3 GB）已取回，不在删除清单里。**删除或保留由你决定**。
3. G 里本轮 `r20_*.tgz` 是否一并删：建议在你确认取回的内容都可用之后删。
4. **H 环境安装轮子**（`tmp/install1214/wheels/*`、`miniforge.sh`，68 个，3.09 GB）：环境 `rlp` 已装好，记录在 `r20_env`；删除后若要重建环境需要重新上传轮子，**建议保留**。

## 取回时发现的 4 个同名不一致文件（`artifacts/v2_runs/t2`）

本机与平台版本是不同内容，不是同一文件的新旧版本：`t11_S1_M2_P1.5S_seed1.log`、`t15_S1_M2_P1.5SClr03_seed1.log`、`t15_S1_M2_P1.5SClr1_seed1.log` 本机版本是 1 轮试跑或干跑日志（0–1 个 epoch），平台版本是 100 轮正式运行日志（各 100 个 epoch 记录），**以平台版本（`artifacts/platform_retrieved/r20_static/.../t2/`）为准**；`deleted_manifest.txt` 本机 3,161 条（2026-12-08 起的本机删除记录）与平台 211 条（2026-12-16 起的平台删除记录）路径无重叠，**两者各自有效，都保留**，不合并。本机副本没有被改动。

## 不删

**TensorBoard 事件**（`events.out.tfevents.*`，233 个，1.82 GB，保留在平台上，用户 2026-12-21 决定）、`RL_pricing_baseline`（9.45 GB，`nyc_small`）、`scenarios`（3.04 GB）、`miniconda3`（6.93 GB）、`artifacts/`（静态 cell、registry、packer）、`RL_pricing_modified/` 代码、所有 `policy_best.pt`（211 个）、CRN 文件、`train_log` 最后一轮、`validation_log.json`、`metadata.json`、`runtime_summary.json`、轻量检查点（18 个，1.05 GB，已取回）、`weights_r20/`、`env_record/`、作业 `.out/.err`、COMMIT。

## 执行方式（等你确认后）

由 FIRST_RUN 会话执行：先把待删路径列表写成平台上的 `~/rlp/tmp/cleanup_r20_<类别>.txt`，逐个核对路径存在和大小与清单一致，逐类删除，记录释放的空间；A 类删除前先确认 `weights_r20` 目录仍在、并随机抽 5 个权重文件核对 sha256。不动清单之外的任何东西。
