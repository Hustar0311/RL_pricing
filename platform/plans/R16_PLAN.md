# R16_PLAN：时钟输入变体（小场景，1 个作业）

**目的**：第十五轮 P1.5S 从常数解起步学不出分时段分成。本轮分清原因是“时间输入的参数化”还是 RL 本身。

**更正**：所有 RL 运行带 `-pe 0`，时间输入是可学习的逐分钟嵌入 `Embedding(1440, 128)`（N(0,1) 初始化，实测标准差 1.0），不是第十五轮代码查证写的 sin/cos ÷ 256。现状是“每分钟一个独立的自由行，不平滑、不共享”，不是“幅度太弱”。已在 `t15_summary.md` 更正。

## 代码（commit 见回复；默认关闭，legacy 与修改前逐位一致）
- `--clock_encoding {legacy,sincos,onehot4}`（`main.py`，默认 legacy）。`model.py::make_time_embedding`：legacy 返回原来的 `torch.nn.Embedding(max_len, dim)`（同样的随机数消耗）；`sincos` / `onehot4` 返回 `ClockEmbedding`：固定的日内时钟特征（sin/cos(2πt/1440)，幅度 1；或 4 个 6 小时时段 one-hot）经一个无偏置线性层映射到第一层宽度，输出形状与原嵌入相同，加在第一层预激活上。网络其余部分不变，第一层输入维度不变。
- 对已有检查点：legacy 的 state_dict 键、形状、数值不变，可照常加载；新变体的检查点只含新编码（`positional_embedding.table`、`positional_embedding.proj.weight`），只能被同一 `--clock_encoding` 加载，评估由 `t2_crn.py` / `post_run.py` 用同一个 `build()` 生成参数，自动带上该开关。
- 新变体：`P1.5SC_sincos`、`P1.5SC_onehot4`（`tools/t2_run.py`）= `P1.5SClr03` + 时钟开关（分成行学习率 ×0.3，残差界 ±0.2，常数解 `S1_M2_start_P1.json` 热启动，`--residual_zero_init`，`--log_action_stats`）。结果文件夹标签带 `_clksincos` / `_clkonehot4`，不会与已有运行混在一起。
- 测试：`tests/test_clock_encoding.py`（legacy 的 ActorCNN / TwinCriticCNN 与第十五轮提交 9252e3f 的 `model.py` 逐位一致：state_dict 与前向输出 `torch.equal`；新编码周期、形状、可训练；参数构造只差时钟开关与标签）。全部测试 143 通过（含 4 个新测试），1 跳过。
- 本机微缩检查：两个变体各跑 1 个 epoch（23 s），sincos 另跑 5 个 epoch + 验证 + 20 天 CRN 评估（99 s + 57 s），均 exit 0；检查产物已按清单删除（`tmp/r16_delete_list*.txt`）。

## 作业

| 作业 | 内容 | 核数 | 预计墙钟 | 预计费用 |
|---|---|---|---|---|
| `cpu_t16_a`（`platform/jsub/cpu_t16_a.jsub`，清单 `platform/manifests/t16_a.txt`） | S1×M2：`P1.5SC_sincos` 种子 1–3，`P1.5SC_onehot4` 种子 1–3；6 个运行并行，每个 5 线程，8 个验证日，100 epoch；前缀 `t16_`；开头 `check_scenarios.py S1` | 30 | ≈ 1.0–1.1 h（依据：第十五轮同规模作业 `cpu_t15_a` 实测 62 分钟） | ≈ 1.3 元（30 核 × 1.1 h × 0.04）；上限按 1.5 h 计 1.8 元 |

合计 1 个作业，30 核，不排队；费用远低于 5 元。本作业不依赖其他作业；不提交计划以外的作业。

## 取回
`python platform/retrieval.py --prefix t16 --out ../retrieve_t16.txt`（运行标签 `t16<变体>W25`，现有正则已匹配 `t16S15Cclksin…` / `t16S15Cclkoh4…`，无需改代码）。取回到 `artifacts/platform_retrieved/t16/`。无静态 cell，不需要 `--include-static`。

## 取回后（本机，每步 ≤ 30 分钟）
`python tools/t16_summary.py` → `artifacts/v2_runs/r11/t16_summary.md`：每个种子的 CRN 利润、最优 epoch、验证曲线、最终分成、极差、与 (b) 形状 [0.24, 0.347, 0.337, 0.228] 的相关系数；与第十五轮 `P1.5SClr03`（旧时钟）的对照表；判定；对报告的影响。

判定（沿用第十五轮并加回撤条件）：3 个种子中 ≥ 2 个同时满足 利润 ≥ 常数静态 + 550、分成极差 ≥ 0.05、验证利润最大回撤 ≤ 5%，记“学得动”。若学得动，再另写计划（`P1.5S_<更好的时钟>` 从 (b) 起步，3 个种子），**等确认后才提交**，不与本作业一起。
