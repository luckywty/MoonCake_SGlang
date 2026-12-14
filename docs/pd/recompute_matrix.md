# B0 / B1 / B2 实验矩阵补测

已完成的 [2026-12-14 实验总结](results/length-coverage-1k-4k-20261214-01/README.md)
包含 108 次正式运行的汇总、27 对同批次 B0/B2 测量和 12 组输出校验。

推荐通过 [run_matrix.sh](../../tools/pd/bench_recompute/run_matrix.sh) 启动
[run_matrix.py](../../tools/pd/bench_recompute/run_matrix.py)。默认只做离线审计并生成计划。
只有显式传入 `--execute` 才会启动推理服务。原始实验目录只读。

## 补测范围

| 输入长度 | 素材覆盖率 | B0 普通准确 Prefill | B1 旧版选择性重算 | B2 逐层加载 |
|---|---|---|---|---|
| 1024 | 0%、25%、75% | 复用 retry05 | 复用 retry05 | 新测 |
| 1024 | 50% | 新测 | 复用 retry04 | 新测 |
| 2048、4096 | 0%、25%、50%、75% | 新测 | 复用 retry04 | 新测 |

每个配置三个 repeat，每个 repeat 执行 16 个正式目标。沿用相同输入和请求顺序。已有 45 次运行、
720 条正式请求。新增 27 次 B0 和 36 次 B2，共 1008 条正式请求。完成后有 36 个配置、108 次运行。
旧版 B1 及官方 A 不进入新任务队列。

## 运行

在项目根目录使用原 Python 环境。以下命令共用同一输出目录，首次使用时应选一个尚不存在的目录。

```bash
cd /root/MoonCake_SGlang
RUN=tools/pd/bench_recompute/run_matrix.sh
OUT="实验结果/length-coverage-1k-4k-$(date -u +%Y%m%d-%H%M%S)"

# 离线计划，复算历史指标并生成 75 项任务清单
bash "$RUN" --output-dir "$OUT"

# 前 12 项是新版正确性校验，完成后暂停
bash "$RUN" --output-dir "$OUT" --execute --resume --max-jobs 12

# 复核已有任务，执行剩余项，生成完整汇总
bash "$RUN" --output-dir "$OUT" --execute --resume

# 需要单独复算当前结果时使用
bash "$RUN" --output-dir "$OUT" --report-only
```

- 启动脚本默认使用 `/root/.venv`，可用 `MINISGL_VENV` 指定其他虚拟环境。
  它将虚拟环境及 CUDA 的 bin 目录加入子进程 PATH，并在预检或执行前验证 `ninja --version`。
  直接调用 Python 解释器时也应先激活虚拟环境，确保 Worker 首次编译算子时能找到 ninja。
- 如需同时检查资源，可以在第一条生成计划的命令中添加 `--preflight-only`。它会查询 GPU、
  CPU 掩码、NUMA、模型清单、主机内存、共享内存、端口和软件版本，不会加载模型。
  真实显存峰值、共享池注册和数据驻留需要实际 Worker 启动才能验证。
- 也可直接对全新目录执行 `--execute` 完成全部阶段。已有目录只接受 `--execute --resume`
  或 `--report-only`。`--max-jobs N` 只计本次新增的 N 个成功任务，包括校验任务。
  续跑请保留原 OUT 值及命令行资源设置。不要同时运行两套占用相同 GPU 和端口的实验。
- 默认模型为 `/root/fshare/models/Qwen/Qwen3-8B`，可通过 `--model-path` 指向同一模型的其他位置。
  预检比对模型配置摘要、权重分片名称和大小，不读取全量权重做哈希。
- 默认历史根目录为 `实验结果/length-coverage-20261210-01/`。归档整体移动后可用
  `--history-root` 指定其新位置。保留 inputs、summary-retry05.json、两个批次的 r1 目录、
  measure-retry04、measure-controls-retry05 和 mechanism-retry05 的原始数据与目录结构。
  计划绑定该历史报告和 45 份样本的校验值。缺失或不匹配时停止，避免自动重跑已有配置。
- 自动从可用 CPU 中选择不同 NUMA 节点上的 P 和 D 各 3 核，另选 2 核用于前端和客户端。
  可用 `--prefill-cpus`、`--decode-cpus`、`--frontend-cpus` 显式配置互斥掩码。
  P/D 的 CPU 节点由掩码推导，也可显式指定。GPU 内存节点由 PCI 拓扑确定。GPU 顺序默认为
  `--gpus 0,1`，分别对应 Prefill 和 Decode。

## 运行与恢复规则

- 复用长度覆盖率实验的 `commands`、`preflight`、`verify_gate`、`execute_job` 和 `read_runs`。
  通过任务清单直接生成 B 组命令，保留原驱动的六格 mechanism 默认行为。
- 每项使用新 Worker 和新 32 GiB 共享池。先准确填充 8192-token 素材，执行 8 个独立预热目标。
  Qwen3-8B、BF16、TP=1、FlashInfer FA2、并发 1、输出 64 tokens。正式测量关闭 profile。
- 新版本的 12 个校验任务各执行 16 个 r=1 目标和 16 个强制准确参考，共 384 条校验请求，
  与正式计时分开。每个目标均须逐 token 一致。旧 r=1 只能覆盖对应历史版本。
  进入正式测量前，检查当前源码指纹与全部 192 个目标的校验证据。
- B0 使用启用相同工作区的 Worker，发送 `policy=None`。B2 使用 ratio=0.15、check_layer=1。
  正命中要求 REQUEST_ONLY、实际命中量正确、真实 batch 为 1、选中量符合冻结输入、
  流水线标记为 1、恢复 35 层、预取深度为 1。0% 走 EXACT 回退。
- 任一失败会停止本次执行，查看 progress.json 和相应 attempt 目录。修复环境后续跑时，
  失败项另建尝试目录。已验收任务重新核验原始文件，校验值改变时停止。
  如果 `service/job.json` 只有非零的 client_exit_code，请查看 `service/run/report.json`
  和 `service/run/samples.jsonl` 中失败请求的 error。原目录续跑须加 `--execute --resume`，
  可用 `--max-jobs 1` 单独验证失败任务。
  源码变更会改变实现指纹，禁止将不同实现混入同一续跑目录。
  `--report-only` 按已冻结的实现指纹重新审计样本，不会启动服务。
- 续跑时位置或设备有变化，会根据实际 GPU UUID、PCI/NUMA、显存、驱动、功耗上限、
  CPU 掩码、模型和依赖版本分批。流程 COMPLETE 表示任务齐备。若出现 SPLIT，
  不同批次的同一配置分行显示，不能合并为同机三次重复的结论。

## 输出文件

| 文件 | 内容 |
|---|---|
| plan.json、new-jobs.csv | 新旧实现指纹、历史运行索引、目标顺序和固定任务顺序 |
| progress.json | 进度、当前任务、已验收项及错误原因 |
| 各阶段下的 attempt-NNN/ | preflight.json、accepted.json 或 failure.json，service 下保存进程日志与原始 run 文件 |
| runs.csv、matrix.csv | 逐次结果、每批次每配置的中位数和范围。待测指标为空 |
| paired_repeats.csv、comparisons.csv | 同次配对、三次变化的中位数和范围、方向及可比性 |
| token_comparisons.csv | 同一输入的 B1/B2 输出差异数量和首个差异的零基位置 |
| summary.json | 上述统计和状态的机器可读汇总 |

TTFT 从计划发送时刻算到首 token 到达，E2E 从计划发送时刻算到请求结束。TPOT 为首末 token 间隔除以 63。
同时报告第一个 token 间隔、所有 ITL、P50/P95、全排空吞吐量、五段服务墙钟和本地/远端 KV
传输字节数。缺失字节不补零。相同批次逐 repeat 的 TTFT 降幅为 100% × (1 − 新值 / 原值)，
吞吐变化为 100% × (新值 / 原值 − 1)。正值表示改善。

同批次正命中标为 SAME_COHORT。零命中同批次标为 FALLBACK，反映查找和回退开销。
跨批次标为 HISTORICAL_ONLY，保留两侧时间但不计算归因百分比。新测 B0/B2
最多形成 7 格正命中对照和 2 格回退对照。B1/B2 输出差异单列，不能据此推断任务质量。
并发 1 的合成实验仅衡量该负载的处理效率，P95 用于观察波动。
