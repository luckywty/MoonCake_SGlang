# P5：系统质量与性能实验

更新日期：2026-12-03（Asia/Shanghai）。用户已报告 P4 远端 `GPU_BATCH_SMOKE_PASS`，
完整 JSON 尚未归档，并明确授权进入 P5。本阶段交付实验入口、诊断与 CPU 回归；
系统质量和净收益需要远端实测，不能由 P4 smoke 或本地 CPU 测试替代。功能仍默认关闭。

## 比较范围

保留 A/B 两组：A 是官方固定 `9a91cfaf` 的两个 TP=1 Unified、eager、least-inflight；
B 是 GPU0=P/GPU1=D、shared_pool_handoff + shared_shm，按请求显式启用重算。
eager 指关闭 CUDA Graph，不能据此关闭或声称关闭官方 overlap scheduler；保留既有 A 实际行为。
新实验使用独立 `bench_recompute` 入口，不修改原 E0/E1/E2，不把 r<1 的 token 分歧算作原 E0 通过。
报告解释整套系统差异，不能把收益单独归因于 DRAM 或选择性计算。

P5 的 B 实验前端固定连接一个 P/D 对，使用真实底层共享池代理生命周期，显式线程池与准入。
它提供重算策略和实际交接诊断；不是原 full 的 RoutedPD/cache-aware 前端性能复测。
前端差异及其 CPU 成本属于本次系统测量，不能将本次与旧 full 的绝对数字直接拼接。

每个 `run_system.py` 进程只测一组、一种 ratio/check-layer、一个负载档、一个 repeat 编号。
策略和负载扫描通过多次独立启动完成，不能把连续缓存状态假装成独立重复。
正式实验建议至少 3 次独立重复，按预先决定的顺序交替 A/B；保留全部过载和退化档。

## 固定输入与缓存隔离

`make_system_workload.py` 只读取已有本地 tokenizer，生成固定 raw token IDs，不读权重、不联网。
每个长度包含 nohit、lowhit、highhit、prefix 四类对照。源按 256-token 块、目标按 16-token 步长
校验跨全部源的实际内容覆盖；`matches=[]` 而目标实际含源内容会被拒绝。
512-token 输入中的 lowhit/highhit 都可能覆盖 256 tokens，报告使用实际比例，不从名称推断高低。

`--cases-per-cohort` 扩大独立目标数，同一长度/类别共享源，避免源工作集随请求数线性膨胀。
synthetic 数据没有质量标签，仅用于功能/性能；自然任务应另提供有 `purpose="quality"`、
`expected_token_ids` 的 JSONL。格式沿用 P1 并增加 cohort，但 P5 严格检查全源覆盖，
旧 P1 合成文件不一定满足，不能直接把其 matches 当作在线目录指令。

默认实验要求每次重新启动 Workers 和新池，B 预检拒绝已有 READY/STAGED/临时页或活跃交接。
A 接口无法证明缓存为空，必须从外部重启两个官方 Worker，前提写入 run.json。
只预填充唯一源，并用源做 warmup；正式目标每个最多使用一次。
B 的 warmup 对已登记源显式执行重算，预热稀疏后端；它不发布新的素材，也不使用正式目标。
默认 source warmup 不保证所有实际 batch shape 的首次编译/调优成本都已消除，应保留版本与启动日志。
准确目标会登记为新素材，因此 r=1 校验单独运行：先执行全部 r=1 目标，最后执行准确目标参考，
然后退出。校验后要重启再测性能。只换 output-dir 或重置 D 观测窗口都不会清缓存。
需要研究稳态重复请求时，显式使用 `--allow-warm-cache` / `--allow-repeat-targets` 并单独解释缓存演化。

声明覆盖仅表示内容可用，实际 READY 页、索引预算、淘汰与 claim 决定真正覆盖。
记录实际 v1 回退或 v2/REQUEST_ONLY、matched_tokens、selected_tokens、batch_size 与 batch_sequence。
预期命中却准确回退不能冒充“选择性重算已验证”。临时整页与准确缓存隔离沿用 P3/P4。

## 测量与报告

- closed_loop：固定客户端 lanes，每次完成后补发；不声称 lanes 等于 D Decode batch。
- poisson：预生成固定开环到达计划，A/B 使用相同 seed/repeat。按计划时间发出，不等上一请求；
  客户端容量满时记失败，不能静默跳过或改成闭环。QPS=0 仍保留空窗口与 health。
- TTFT 同时报告计划到达到首 token，以及实际发起到首 token；client_lag 单列。
  吞吐分别以注入窗口和完整排空墙钟为分母，失败与部分输出保留在请求分母和接收 token 数中。
- r=1、warmup、source_warmfill、diagnostic 和 measure 分开；严格检查输出长度、序号、DONE。
  未给实际数据的阶段保留空值，不补零；取消先排空 HTTP，再保存未发与部分完成记录。

每个新输出目录包含 `run.json`、原样 `workload.jsonl`、`samples.jsonl`、`health.jsonl`、`report.json`；
给定策略时另保存原样 `quality-policy.json`。run.json 在发请求前固定参数、SHA、版本和调度计划。
目录不能已存在，原始记录不能在汇总时筛去失败或慢请求。

health 周期记录 D 实际 Decode 行数/墙钟观测、目录 source busy 次数/等待及水位。
`recent_batches` 有界，采集间隔太长会丢逐批明细；累计观测与实际采到的明细必须分开解释。
D 非 Decode 前向比例包含传输与控制，不能称物理 GPU 空闲率。

任务质量用预声明 expected_token_ids 的精确前缀匹配，失败算错；greedy 一致率仅是输出对照，
不能冒充任务准确率。系统 HTTP 客户端不提供 teacher-forcing logits，报告明确标记未测；
需要 KL/逐层 KV 时保留 P1 离线入口，作为独立数值证据，不伪装为本次系统指标。

无 `--quality-policy` 始终 UNASSESSED。给策略时，原文件字节哈希必须与所有正式 run 的启动声明
一致，事后增加/更改阈值不判通过。策略包括：schema_version=1、min_repeats、min_quality_cases、
min_baseline_task_accuracy、max_task_accuracy_drop、min_success_rate、min_ttft_reduction_pct、
required_variant_ids、required_benefit_strata（每项 cohort/load_kind/load_level）。
阈值由用户在实测前确定，没有内置质量容忍建议。缺 A/B、标签、重复、必要策略/负载或 r=1
对应检查层/Prompt/输出长度证据时不能候选通过；CANDIDATE_PASS 也保持 promotion_authorized=false。

## 远端先跑小规模流程

在双 GPU 服务器上执行，模型仍为只读挂载。不同时运行 A 和 B 占用同一对 GPU。
打开同一台服务器的三个终端；每个新终端都先执行 `cd /root/MoonCake_SGlang` 与
`source .venv/bin/activate`，目录和虚拟环境不会从另一个终端继承。
先生成 8 个目标（2 个长度×4 类），没有质量标签：

```bash
cd /root/MoonCake_SGlang
source .venv/bin/activate
python tools/pd/bench_recompute/make_system_workload.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --lengths 512,768 --cases-per-cohort 1 \
  --output /tmp/minisgl-p5-smoke-workload.jsonl
```

B 终端 1 启动新集群，参数取小规模预算。重算、诊断分别有显式开关：

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
python -m minisgl.disagg.launcher \
  --model /root/fshare/models/Qwen/Qwen3-8B \
  --num-prefill-workers 1 --num-decode-workers 1 \
  --prefill-gpus 0 --decode-gpus 1 --base-control-port 30001 \
  --base-mooncake-port 30101 --pd-transfer-backend shared_pool_handoff \
  --pd-dram-cache-mode shared_shm --pd-dram-cache-bytes 4294967296 \
  --pd-max-registered-bytes 4294967296 --pd-enable-selective-recompute \
  --pd-recompute-workspace-mib 512 --pd-recompute-max-batch-size 4 \
  --pd-recompute-batch-tokens 2048 --pd-batch-wait-ms 2 \
  --dtype bfloat16 --page-size 16 --attention-backend fi \
  --max-seq-len-override 1024 --max-extend-length 2048 \
  --max-running-requests 8 --num-pages 512 \
  --disaggregation-decode-enable-radix-cache --no-gateway
```

B 终端 2 等两个 Worker ready 后启动专用 SSE 前端：

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
python tools/pd/bench_recompute/system_server.py \
  --prefill 127.0.0.1:30001 --decode 127.0.0.1:30003 \
  --port 18080 --max-seq-len 1024 \
  --max-inflight-requests 32 --stream-workers 64
```

B 终端 3 先执行独立 r=1 校验；输出 COMPLETE 表示流程完成，查看 summary.r1_gate.status：
先等待终端 2 显示 `Application startup complete`，或确认 `http://127.0.0.1:18080/health` 为 ready，
再发请求。仅 Workers ready 还不代表 SSE 前端已经 ready。

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
python tools/pd/bench_recompute/run_system.py \
  --group b --url http://127.0.0.1:18080 --enable-recompute \
  --mode r1_gate --workload /tmp/minisgl-p5-smoke-workload.jsonl \
  --check-layer 1 --concurrency 2 --output-tokens 16 \
  --output-dir /tmp/minisgl-p5-gate-layer1
```

先在终端 2 对前端按 Ctrl-C，等退出；再在终端 1 对 launcher 按 Ctrl-C，等退出。
重新执行终端 1/2 的启动命令获得新池，等待 Worker 与前端分别 ready，再执行正式 B 小测：

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
python tools/pd/bench_recompute/run_system.py \
  --group b --url http://127.0.0.1:18080 --enable-recompute \
  --workload /tmp/minisgl-p5-smoke-workload.jsonl \
  --ratio 0.15 --check-layer 1 --repeat 0 \
  --load-kind closed_loop --concurrency 2 --output-tokens 16 \
  --output-dir /tmp/minisgl-p5-b-r015-c2-repeat0
```

停止 B 后，用已有官方服务器入口单独启动 A。此处 profile=e1 仅复用显式 HBM 页预算，
1.125 GiB 对应每卡 512 页，与上述 B 相同；不运行旧 E1/E2 工作负载：

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
python tools/pd/bench_ab/server_runner.py \
  --group a --profile e1 --e1-hbm-gib 1.125 --smoke \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --official-repo /tmp/minisgl-official-9a91cfaf \
  --max-seq-len 1024 --max-prefill-length 2048 --max-running-requests 16 \
  --port 18080 --idle-memory-mib 4 \
  --output-dir /tmp/minisgl-p5-a-server-repeat0
```

A 显示 READY 后，另一个终端执行同一输入/策略标签，A 不执行近似重算：

```bash
python tools/pd/bench_recompute/run_system.py \
  --group a --url http://127.0.0.1:18080 \
  --workload /tmp/minisgl-p5-smoke-workload.jsonl \
  --ratio 0.15 --check-layer 1 --repeat 0 \
  --load-kind closed_loop --concurrency 2 --output-tokens 16 \
  --output-dir /tmp/minisgl-p5-a-r015-c2-repeat0

python tools/pd/bench_recompute/system_report.py \
  --inputs /tmp/minisgl-p5-a-r015-c2-repeat0 \
           /tmp/minisgl-p5-b-r015-c2-repeat0 /tmp/minisgl-p5-gate-layer1 \
  --output /tmp/minisgl-p5-smoke-summary.json
```

没有标签与策略时，此处应为 UNASSESSED。不要把 COMPLETE 写成质量/性能 PASS。
每次脚本运行结束，常驻服务器仍继续运行；下一次 source-only 测量要正常停止并重新启动。

## 正式扫描与分段诊断

准备更大目标集合可用 `--lengths 512,2048,4096,8192 --cases-per-cohort 64`。
每次输入 1024 个不同目标，源仍只有 16 个不同 Prompt（约 8.16 GiB KV），B 池须覆盖源与临时输出。
不要沿用小测 4 GiB 池来声称源全部驻留；可以使用原 32 GiB DRAM 池配置。
8192 输入加输出至少要 8256 context；P 的整 Prompt budget 至少 8192，工作区需要重新校验。
正式配置可将 B 改为 32 GiB DRAM 池、1024 个 GPU 页、context=9216、Prefill budget=8192，
A 用 profile=e1/e1-hbm-gib=2.25 获得同样每卡 1024 页，context/budget 同 B；这些值均须写入原始运行记录。
24 GB 卡的实际可并发数由启动页预算和运行时准入决定，不能承诺 8 个 8K 请求同时驻留。

扫描 ratio=0.15/0.3、check-layer=1/2、closed_loop concurrency=1/4/8，以及
poisson QPS=0/0.5/1/2、seconds=120，每档 repeat=0/1/2。
Poisson 用 `--load-kind poisson --qps 2 --seconds 120` 替换闭环参数；完整保留排空。
先检查预生成到达数是否有足够 distinct targets，不够时增加 cases，禁止静默重复。
这些是实验点，不是硬件适用性或收益承诺；各次重新建池，保持相同数据、资源预算与采样。
实际 NUMA 绑定沿用服务器核实结果，不复制旧机器的 CPU/node 编号。

分段诊断另起新 B，在 launcher 上增加 `--pd-recompute-profile`，client 使用 `--mode diagnostic`。
正式 measure/r1_gate 会拒绝 profile-enabled Worker，诊断样本不混入性能分位数。
每批记录 dense_plan、early_layers、check_qkv、score_select_write、sparse_plan、sparse_layers_head
的 CPU 提交墙钟和同流 CUDA Event span，现有尾事件完成后读取，不另加每段同步。
GPU span 可包含流中等待与 CPU 提交空隙，不是纯 kernel 时间；未单独拆开的 H2D/re-RoPE/采样
继续保留明确的服务墙钟口径，不虚构 GPU 分段。
还记录 ready_wait_ms 与生命周期 allocator allocated/reserved 峰值；没有重置全局峰值，
因此不能称“本请求的峰值”。共享批次时间按 P 实例与 batch_sequence 去重，不按成员累加。

## 本轮实现与验证

新增文件集中在 `tools/pd/bench_recompute/system_*.py`、`run_system.py`、
`make_system_workload.py`、`recompute/profiling.py` 与相关 core/integration 测试。
旧目录、v1/v2 schema、原 A/B 定义不改；仅显式 profile 时记录额外诊断。
P4 原始报告仍待归档，本轮 GPU 系统实验需用户在远端运行；P6 不自动启动。

主要交付文件如下：

| 文件/模块 | 内容 |
|---|---|
| `bench_recompute/system_workload.py`、`make_system_workload.py` | 全源覆盖校验、固定 raw IDs、独立目标与共享源合成 |
| `bench_recompute/system_server.py` | 独立 SSE、真实交接元数据、取消与有界线程池 |
| `bench_recompute/run_system.py` | 单档开/闭环、独立 r=1、原文件冻结、失败/取消分母、周期观测 |
| `bench_recompute/system_report.py`、`system_observation.py` | A/B 指标、质量策略与原始运行审计、批次去重、D 实际并发和 source 水位 |
| `recompute/profiling.py`、`executor.py`、`serving.py` | 默认关闭的六段 CPU/CUDA span 与生命周期 allocator 高水位 |
| Engine/Server/Launcher/Worker 配置、`disagg/recompute_service.py`、`service.py` | profile 透传、既有尾屏障后采集、ready 等待与 health 标志 |
| `tests/core/test_recompute_system_*.py` | 工作负载、SSE、调度计划/取消、分母/策略/r=1审计、诊断和观测 |
| `tests/integration/test_pd_recompute_system.py` | 真实 SHM → P/D TCP → HTTP/SSE → measure 的 CPU 端到端、失败/断连回收与源只读 |
| README、总方案、P4/P5 说明 | 当前边界、命令与验证记录 |

2026-12-03 最终完整 CPU 回归退出码 0（相对 P4 新增 165 项测试）：

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
.venv/bin/python -B -m pytest \
  tests/disagg tests/integration tests/core tests/misc tools/pd/bench_ab/tests \
  -q -o addopts='' -p no:cacheprovider
```

```text
1259 passed, 19 skipped, 117 subtests passed in 85.23s (0:01:25)
```

日志：`/tmp/minisgl-recompute-p5-20261203-cpu-final.log`；工作区持久副本：
`/home/wty238388/ai-infra/MoonCakeSGlang/work/recompute-p5-20261203/cpu-final.log`。
首次组件组合测试发现测试文件跨目录导入依赖，已修复；首轮完整回归 1258 项通过后，
再收紧 r=1 输出长度证据并完成上述最终重跑。CPU 小模型与 Event seam 不冒充 GPU 实测。
AST、CLI help、文档本地链接和 `git diff --check` 通过。本轮没有加载/复制模型权重、没有远端 GPU 测试，
没有修改原 A/B 工作负载定义；P5 系统质量和净收益尚未验收。
