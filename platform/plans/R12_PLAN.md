# 第十二轮（小场景）最终方案与提交清单（2026-12-16，只写方案，未提交）

代码已写完并测试（`tests/test_r10_plumbing.py` 7 项通过）；生成器 `platform/make_plans_r12.py`。**不需要 T7 冻结评估上平台**：25 个冻结策略 × 5 情景 × 20 天已在本机跑完（约 25 分钟），结果见 `artifacts/v2_runs/r11/t7_summary.md`。平台只需要下面 3 个静态作业和 4 个 RL 作业。

## 提交清单

| 阶段 | 作业（`platform/jsub/`） | 内容 | 核数/时长 | 费用 |
|---|---|---|---|---|
| 1（可同时提交 3 个） | `cpu_t12_static_t3c.jsub` | S0、S1 × {M3 乘客单边, T3c 司机单边}，协议 v2，每格 15 进程；输出 `r10/proto2/<cell>.json` 与 `_start_{P0,P1,b}.json` | 60 核，约 0.5 h | 约 1.2 元 |
| | `cpu_t12_static_t4.jsub` | S2、S3 × M2（κ̄ 3.6148 / 10.8133，θ_d 0.3 / 0.1），每格 30 进程 | 60 核，约 0.3–0.5 h | 约 1 元 |
| | `cpu_t12_static_t7.jsub` | S1×M2 在披露 A / B / A+B 下重求常数解和 (b)（`--override`），每格 20 进程；cell 名 `S1_M2_discA/_discB/_discAB` | 60 核，约 0.5 h | 约 1.2 元 |
| 2（t3c 静态完成并取回/在平台上可见之后） | `cpu_t12_rl_00..03.jsub` | `t12_t3c.txt` 的 40 个运行（4 格 × {P0, P2S} × 5 种子，每作业 10 个，5 线程/进程，验证 8 天，前缀 `t12_`，热启动用该格静态解） | 各 60 核，约 1 h | 各约 2.4 元，共约 9.6 元 |
| 合计 | 3 + 4 个作业 | 6 个静态 cell（t3c 4 + t4 2）+ 3 个 T7 重求 + 40 个 RL | 墙钟约 2–2.5 h（含两阶段，不含排队） | 约 13 元 |

- 同时运行 ≤ 10、排队 ≤ 2：阶段 1 提交 3 个，阶段 2 提交 4 个，都不超限。
- 作业用 `$RLP_ROOT/RL_pricing_modified` 下的工作树，需要先同步本次提交（见 git 提交）。
- 取回：`platform/retrieval.py` 的规则覆盖 `artifacts/v2_runs/r10/proto2/`（含 `S?_M3*`、`S?_T3c*`、`S2_M2*`、`S3_M2*`、`S1_M2_disc*`）和 `t12_*` 的 results/tests/models；RL 完成后同样用 `platform/verify_t3.py`（前缀 `t12`）核验。
- 取回后本机做：T3c 的 [P2−P0] 交互、T4 的 S2/S3 静态表、T7 披露重求表（与冻结结果并排）。

## 已验证
- M3、T3c 的配置：M3 乘客进入机制开、司机原阈值规则；T3c 乘客原规则、司机有限理性（`before_dispatch`，目标 B κ̄）。
- 微缩模式：`r10_proto.py` 对 S0×M3 和 S0×T3c 全流程跑通；`t2_run.py` 的 P2S 对两个新市场 `--dry_run` 通过。
- 披露开关：`--eval_override KEY=VALUE`、`--eval_demand_shock`、`--eval_driver_shock`（`main.py`、`joint_training.py`、`evaluation.policy_day_scores`）；静态求解的 `r10_proto.py --override`。

## 注意
- S2/S3 的 bdB 场景项已在 `driver_model_v2e_w025_bdB.json`（θ_d、κ̄ 与标定一致），没有新建预设文件，也没有修改现有预设。
- 披露 A 的尺度 c = 0.3068 是在 legacy 顺序、`served` 需求口径下标定的；κ̄ 保持目标 B 值不变（只改信号内容，没有重新标定 κ̄）。结果解释时要说明这一点。
