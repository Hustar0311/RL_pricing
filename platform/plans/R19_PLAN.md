# 第十九轮平台方案（nyc242_sb 上 RL 能否守住静态解；预算上限 14 元）

生成脚本 `platform/make_plans_r19.py`；汇总脚本 `tools/t19_summary.py`；新开关 `--checkpoint_light`（`main.py`、`joint_checkpoint.py`，默认关，单元测试 `tests/test_round19_light.py`）。

## 0. 要回答的问题与判据（看结果之前定）

nyc242_sb 上用第十八轮的 D2 设置（第 0 轮验证 + 探索噪声 ×0.25 + `-alr 3e-6`）从静态解热启动，RL 能否在 30 轮内守住静态解（不是要证明比静态好）。

- **主判据**：第 30 轮策略（不是验证最优点）在 10 个 CRN 测试日（种子 201–210）上相对同类静态解的利润差与配对 95% CI。两个策略都在 −2% 以内 → “242 区上用保守更新的 RL 能守住静态解”；任一低于 −2% → 照实写偏离多少，不追加运行。
- 同时报告：验证利润曲线（相对第 0 轮的百分比）、最优 epoch、第 30 轮学到的四时段价格与分成、区间价格标准差、与 nyc30_sb D2 曲线的对照（第 10、30 轮）。

## 1. 运行设计

| 作业 | 前缀 | 策略 | 热启动（`artifacts/v2_runs/r10/proto2_nyc`） |
|---|---|---|---|
| `gpu_t19_p0` | `d19a` | P0（分成固定 0.75，逐区调价） | `sb_M2_start_P0.json`（静态四时段价） |
| `gpu_t19_p1` | `d19b` | P1S3（价格 + 一个全城分成，`--kappa_lr 0.0003`、分成行学习率 ×0.1、残差 ±0.2、`--residual_zero_init`） | `sb_M2_start_P1.json`（常数 (1.150, 0.150)） |

- 两个作业各 1 张 gpu_old 卡，**并行**；种子 1；30 轮；M2、`sd_v2e_w025_bdB`、before_dispatch、q = 1、2880 分钟日、CRN 10 天，与第十七轮 nyc242_sb 相同。
- D2 的额外参数（`T2_EXTRA`）：`--validate_at_start --explore_noise_scale 0.25 -alr 0.000003 --checkpoint_light`，其余与第十八轮 D2 逐项相同（`-alr` 3e-6 = 默认 1e-5 ×0.3）。
- 验证：8 个日（种子 301–308，整段 2880 分钟），第 0、5、10、15、20、25、30 轮（共 7 次）；`T2_VAL_EVERY=5`、`T2_CKPT_EVERY=5`（整除，`main.py` 校验）。

## 2. 检查点与存储（与设计稿的差别，需要你知道）

- 实测：一个完整检查点 ≈ **57 GB**（第十七轮 `joint_checkpoint_12.pt` 60,146,983,377 B，含 10 个 epoch 的回放缓冲区），**不是“12 轮合计 57 GB”**。按“最新 2 个 + 最优 + 第 30 轮”保留完整检查点，单个运行会同时有 ≈ 3–4 个（写新文件时还要多一个），**峰值 ≈ 170–230 GB，两个运行 ≈ 340–460 GB**，而 `~/rlp` 现已 298 GB（`platform/retrieval.py` 注释记的配额 2 TB，没有在平台上核实），合计会到 ≈ 0.65–0.75 TB，放得下但占用大，每次写 57 GB 还要花几分钟。
- 做法：新开关 `--checkpoint_light`，检查点只存权重、优化器状态和 contract，**不存回放、环境和 RNG**（文件为几十 MB 级）；评估（验证、CRN、导出）只需要这些，**保留规则不变**（`--keep_checkpoints 2`：最新者 + 验证最优 + 第 0 轮 + 第 30 轮）。
- 代价：轻量检查点**不能续训**。作业中途出错只能删掉 d19 运行目录后整段重跑（最坏损失一个运行 ≈ 6 元）。第十八轮 6 个运行与第十七轮 6 个运行都没有中途失败。如果你更想要可续训，要用完整检查点，峰值存储如上，需要先在平台上核实配额。
- 取回时检查点不取（取 `validation_log.json`、CRN、训练日志、`policy_best.pt`）。

## 3. 内存核对

- gpu_old 节点：`rtx3090gpu01`，内存 **377 GB**、RTX 3090 24 GB（`platform/TIMING.md`）。
- 第十七轮门槛实测 nyc242_sb P1S3：进程内存 **62 GB**，显存 675 MB；回放缓冲区在第 10 轮后满，之后稳定。两个运行并行 ≈ **124 GB < 377 GB**，同一节点也放得下，所以**拆成两个作业、两张卡并行**，不需要串行。
- 没有实测的是 nyc242_sb 上的 P0（第十七轮门槛只跑了 P1S3；原场景 P0 为 46 GB），按同量级估计，余量 3 倍；FIRST_RUN 提交后看 `free -g` 与作业日志的 `peak_rss_mb`。轻量检查点不再序列化回放，写检查点时的瞬时内存峰值比第十七轮更低。

## 4. 时长与费用

单个运行（第十七轮实测：每轮 ≈ 309 s，8 天验证 ≈ 31 min；CRN 10 天按 ≈ 39 min）：

| 项 | 时间 |
|---|---|
| 训练 30 × 309 s | 2.6 h |
| 验证 7 × 31 min（含第 0 轮） | 3.6 h |
| `post_run`：验证最优 epoch 的 CRN + 导出 | 0.7 h |
| 第 30 轮的 CRN（主判据） | 0.7 h |
| 合计 | **≈ 7.5 h** |

- 每个作业 7.5 卡·小时 × 0.8 元 ≈ **6.0 元**，两个作业 **≈ 12.0 元**，**在 14 元内**。墙钟约 7.5 h。
- 最优 epoch 很可能是第 0 轮（第十八轮六个运行都是），这时 `post_run` 的 CRN 评的是起点策略本身（与静态同类解一致），约 0.65 h/运行 ≈ 1.0 元算是冗余，但 `verify_t3` 要这份证据，保留。
- 风险：如果每轮或验证比第十七轮慢 1.3 倍（门槛的容忍上限），总时长 ≈ 9.8 h/运行，**两个作业 ≈ 15.6 元，会超过 14 元**；可降低的办法是验证改 4 天（每次 ≈ 16 min，两个作业省 ≈ 2.6 元），但曲线口径与第十七轮不同。默认 8 天。

## 5. 提交前核对（FIRST_RUN）

1. 平台代码同步到包含本方案的提交，重新打包上传。
2. 同名检查：平台上没有 `d19a`、`d19b` 的运行目录；`artifacts/v2_runs/r10/proto2_nyc/` 下有 `sb_M2_start_P0.json`、`sb_M2_start_P1.json`；有则报告、不覆盖。
3. 两个 jsub 的 `T2_EXTRA`、`T2_EPOCHS=30`、`T2_VAL_EVERY=5`、`T2_CKPT_EVERY=5`、`T2_VAL_DAYS=8` 与上表一致。
4. 只提交 `gpu_t19_p0.jsub`、`gpu_t19_p1.jsub`；提交后只读监控；失败先报告我。
5. 取回：`retrieval.py --prefix d19a`、`--prefix d19b`，核对 sha256，解到 `artifacts/platform_retrieved/t19/`。

## 6. 跑完之后

- 本机 `python tools/t19_summary.py` → `artifacts/v2_runs/r11/t19_summary.md`；写文档库第十九轮笔记、代码报告一节。
- **平台清理**：取回并核对 sha256 之后，列出可删清单（`d19a`、`d19b` 的模型目录与中间文件、取回压缩包），**删除等你确认**；上一轮盘点出的清单仍未执行。

## 7. 补充（2026-12-20）：第 30 轮 CRN 缺失与补评作业

- 现象：两个作业 rc = 0，`.out` 里 `epoch 30 exit 0`，`.err` 为空，但平台上没有任何 `crn_test_epoch30*.json`（只有 post_run 写的 epoch5 / epoch0 文件）；两个运行的 `joint_checkpoint_30.pt`（65 MB）都在。作业时长（6.5 h、5.9 h）也比计划的 7.5 h 短，说明最后一步没有真正评估。
- 代码读下来 `--eval_epoch 30` 应当加载第 30 轮并写 `crn_test_epoch30.json`；FIRST_RUN 提出的“`--eval_checkpoint best` 覆盖了文件”与代码不符，原因未确认。**一个可疑差别**：作业里最后一步的 `t2_crn.py` 没设 `T2_DEVICE`，用的是 CPU（post_run 那步由 job_packer 设了 cuda）。
- 补评作业 `gpu_t19_crn30.jsub`：一张 gpu_old 卡，只评估（不训练），顺序对 d19a（P0）、d19b（P1S3）各做第 30 轮 CRN 10 天；设 `T2_DEVICE=cuda`、`T2_CRN_VERBOSE=1`（`t2_crn.py` 新增，打印 main.py 的输出和命令，便于看清原因）；结束后 `find` 列出新文件。约 2 × 0.65 h = 1.3 卡·小时，**≈ 1.1 元**；两个作业合计总费用 ≈ 9.9 + 1.1 = **11 元**，在 14 元内。
- 需要用户确认后由 FIRST_RUN 提交；取回只需 `retrieval.py --prefix d19a`、`--prefix d19b`（取 `crn_test_epoch30.json`）。
- **补评第一次失败（作业 166738，9 秒）与原因**：`t2_crn.py` 的 `--w` 默认 1.0，而训练用 w = 0.25，运行名里带 `W25`；不带 `--w 0.25` 时 `build()` 生成的运行名少了 `W25`，指向一个空的模型目录，`main.py` 打印 “No trained model can be found, exit!” 后以 0 退出。这也是原作业末尾那一步没写文件的原因（同一个遗漏）。修正：两个 jsub 的 `t2_crn.py` 调用都加 `--w 0.25`；补评 jsub 里的检查改为 `find`（`results/` 下的目录名以点开头，通配符匹配不到）。失败的两次调用在平台上各留下了几个空目录（名字不带 `W25`），清理清单里列出，不删除。

## 8. 补充（2026-12-20）：d19c = d19b 加 kappa_lr ×0.3

- 起因：核对发现 D2 的“学习率 ×0.3”只作用在 actor（`-alr 3e-6`），P1S3 的全城分成 `kappa` 用独立优化器，`kappa_lr` 仍是 0.0003，d19b 的分成从 0.15 单调降到 0.063。用户确认补跑。
- 作业 `gpu_t19_p1k`（前缀 `d19c`，manifest `t19_p1k.txt`）：nyc242_sb，P1S3，种子 1，与 d19b 完全相同（D2、热启动 `sb_M2_start_P1.json`、30 轮、第 0/5/…/30 轮 8 天验证、`--checkpoint_light`），**唯一改动 `--kappa_lr 0.00009`**（0.0003 × 0.3）。实现：`tools/t2_run.py` 读环境变量 `T2_KAPPA_LR`（默认 0.0003，d19a/d19b 不变）；jsub 里 `export T2_KAPPA_LR=0.00009`，job_packer / post_run / 末尾 `t2_crn.py` 都继承它（`kappa_lr` 在检查点 contract 里，评分必须同值）。
- 末尾 `t2_crn.py` 带 `--w 0.25`（第 30 轮 CRN，主判据：相对静态常数解 1,499,331 在 −2% 以内算守住）。
- 费用：与 d19b 同量级，d19b 用了 21,153 s（5.9 h）+ 第 30 轮 CRN ≈ 0.65 h ≈ 6.5 卡·小时 ≈ **5.2 元**；慢 1.3 倍时 ≈ 6.8 元，**不超过 7 元上限**。内存同 d19b（作业 Max Memory 62 GB）。
- 提交前核对（FIRST_RUN）：平台代码同步到包含本节的提交；没有 `d19c` 的运行目录；jsub 里 `T2_KAPPA_LR=0.00009`、`--w 0.25`、`T2_PFX=d19c`；只提交 `gpu_t19_p1k.jsub`。取回 `retrieval.py --prefix d19c`，解到 `artifacts/platform_retrieved/t19/`。
- 汇报：`tools/t19_summary.py` 已含 d19c，输出每个验证点的分成与验证利润并与 d19b 对照。
