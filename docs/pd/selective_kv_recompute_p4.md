# P4：多请求重算组批与实际 Decode 并发观测

更新日期：2026-12-03（Asia/Shanghai）。用户已明确授权 P4 工程开发。P3 远端已由用户报告
`GPU_SMOKE_PASS`，启动日志显示两个 Worker ready；完整 P3 JSON 尚未收到和归档，不将该单行
结果扩大为所有实机故障、质量或性能条件已经验收。功能仍默认关闭。

后续状态：用户已报告本阶段远端 `GPU_BATCH_SMOKE_PASS` 并明确授权 P5，完整 P4 JSON 尚待归档。
本文保留 P4 交付时的记录；后续系统实验与诊断见 [P5 说明](selective_kv_recompute_p5.md)。

## 执行与调度契约

同一融合 batch 中，每个请求都是 h=0 的完整 Prompt，KV 保留各自独立的私有页；输入行按请求
串联，位置在每请求内从 0 开始。模型每层对整批执行一次矩阵运算，不循环调用逐请求 forward
冒充组批。每请求独立划分 miss/mandatory/optional、评分和稳定 top-k，ratio 可不同。
同批要求检查层相同，最老的 ready 请求决定当前批的检查层，避免某个检查层长期被绕过。

Layer 0 与检查层对全部输入行写新 K/V，检查层 Attention/MLP 与后续层使用各自的 S。
稀疏行仍携带本请求的原位置；每请求只读取自己的 KV 索引，遮罩为 j<=p。
LM Head 取每请求紧凑行中的最后 Prompt 行；整批 sampler 调用一次，各请求长度只推进一次，
输出写回各自 token_pool 行。阶段 Context 独立，异常恢复原绑定，所有批成员在完成屏障前保留。

多请求 FA2 通过公开的 `custom_mask` 布尔分段接口交给 FlashInfer 内部打包；避免手工拼接
packed bytes 时依赖未验证的段尾 padding/indptr 规则。P1/P3 单请求接口和原 packed mask 路径
继续兼容。dense/sparse metadata 每批各规划一次，后续层复用；实际 GPU 多段行为仍待探针验证。

准确请求和融合请求分 batch。服务循环在两类都可运行时轮转，普通 PrefillAdder 保持原语义；
融合 ready 行只使用已分配页，不能再次 allocate_paged，也不能由剩余预算切成 ChunkedReq。
组批限制同时包括请求数、完整 Prompt tokens、实际行/页容量和工作区。单请求超限在 grant 前
准确回退，容量不足不得持有一部分资源无界等待。batch_wait 只用于聚合已经就绪的请求，
不能强制把客户端 lanes 等同于 GPU 实际 batch。

源 H2D 的完成推进与新 forward 的启动继续分离；等待任何已有计算时，也可提交已经完成 H2D
的源额度释放。ready 队列中取消只移除对应请求；共享前向失败则在统一完成屏障后清理所有成员。
REQUEST_ONLY 的 v2 交接、D 私有安装、Radix/历史发布隔离保持 P3 契约。

## 逐层 KV 加载流水线

2026-12-12 起，启用选择性重算的 CUDA Prefill 使用计算流和独立的 restore_stream。
计算当前层时，传输流加载下一层素材 KV，并完成 scatter 和 K 的位置修正。每层分别记录
ready 事件，计算流在进入该层前等待对应事件。单请求与多请求组批共用这条路径。

检查层之前的层会完整计算并写入当前请求的 KV，流水线从检查层开始加载素材。检查层加载
旧 K 后才能评分，后续层加载完整命中区间后再写入选中位置的重算结果。位移素材的位置修正
按请求、按层合并执行，输入保持各片段的原位置和目标位置。

每批借用现有的一个读 staging 槽，传输流按顺序复用该槽。请求结束时释放私有 GPU KV，
源素材 grant 在最后一次已提交传输完成后释放。部分提交失败与取消也通过传输事件排空，
事件完成状态未知时继续持有资源。已有 CPU 参考适配器使用全量恢复路径。

诊断的 metrics 增加 kv_pipeline_enabled、kv_loaded_layers、kv_prefetch_depth。
pipeline_restore_span_ms 表示第一次预取到观察到最终传输完成的墙钟跨度，包含重叠计算。
启用 --pd-recompute-profile 后另外记录 gpu_pipeline_load_ms、gpu_pipeline_relocation_ms
和 gpu_pipeline_overlap_ms。overlap 是加载及位置修正与逐层计算的 CUDA 流事件区间交集，
其中可能包含主机提交间隙。批内请求共享这些观察值，统计时按批去重。

## 参数与工作区

保留显式 `--pd-enable-selective-recompute`。新增：

| 参数 | 默认值 | 语义 |
|---|---:|---|
| --pd-recompute-max-batch-size | 4 | 单个融合 batch 最多请求数 |
| --pd-recompute-batch-tokens | 0 | 0 使用原 Prefill token budget；非零时取两者较小值 |
| --pd-batch-wait-ms | 原默认 2 | 沿用既有等待窗口；实机组批探针可显式用 50 |
| --pd-recompute-workspace-mib | 512 | 保留原额外 GPU 预算，Engine 规划 KV 前扣除 |

工作区下界由最大单请求长度、总 batch tokens 和请求数共同计算，遮罩按 Σ n_i²、评分与索引
按 Σ n_i 计费，并包含分段位打包 padding 和整数 workspace 余量；不能仅按一个短请求估算。
低于预算下界明确拒绝启动。预算估计不等于实际峰值或性能保证。

每个 v2 请求诊断增加 `metrics.batch_size`、`batch_tokens`、`batch_sequence`。
同一个 P Worker 实例内，同批成员拥有相同 sequence；真实 Worker 使用联合 batch 执行器。
只有旧 CPU 测试注入的单请求 callback 时，最多按单请求执行并报告 batch_size=1。

## D 实际执行观测

health.decode_observation 记录实际 Decode forward 中的行数与本进程墙钟持续时间。
有界 recent_batches 包含 sequence、rows、start_ms、duration_ms、request_ids、cache_policies，
可与客户端各类请求的 transfer_id 关联；累计统计不因最近记录淘汰而丢失。
recent_batches 默认只保存最近 64 批，长窗口需要周期采集才能保留逐批明细；累计均值仍覆盖整个窗口。

设一次观测窗口墙钟为 W，每次完成的 Decode 前向耗时为 t_i、行数为 b_i：

```text
mean_rows_during_forward = Σ(b_i * t_i) / Σt_i
time_weighted_rows      = Σ(b_i * t_i) / W
non_decode_forward_fraction = 1 - Σt_i / W
```

计时覆盖本次 prepare、forward、采样完成，不是纯 CUDA kernel 时间。
non_decode_forward_fraction 包含安装、传输、控制及真正空闲，不能标为物理 GPU 空闲率。
未结束的 forward 尚未计入累计值，应在排空后读取完整窗口；客户端并发数不能替代该观测。
可通过 Worker 控制 RPC `{"op":"decode_observation_reset"}` 重置窗口，不改变缓存或请求。
重置跨越已有前向时仅计新窗口部分。客户端应在已知窗口边界重置并保存前后 health。

## 远端验证入口

使用新池或未使用的 seed。仍在同一台远端服务器的两个终端运行，模型只读挂载，不复制权重。
终端 1：

```bash
cd /root/MoonCake_SGlang
source .venv/bin/activate
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
python -m minisgl.disagg.launcher \
  --model /root/fshare/models/Qwen/Qwen3-8B \
  --num-prefill-workers 1 --num-decode-workers 1 \
  --prefill-gpus 0 --decode-gpus 1 --base-control-port 30001 \
  --base-mooncake-port 30101 --pd-transfer-backend shared_pool_handoff \
  --pd-dram-cache-mode shared_shm --pd-dram-cache-bytes 4294967296 \
  --pd-max-registered-bytes 4294967296 --pd-enable-selective-recompute \
  --pd-recompute-workspace-mib 512 --pd-recompute-max-batch-size 4 \
  --pd-recompute-batch-tokens 1024 --pd-batch-wait-ms 50 \
  --dtype bfloat16 --page-size 16 --attention-backend fi \
  --max-seq-len-override 1024 --max-extend-length 1024 \
  --max-running-requests 4 --num-pages 512 \
  --disaggregation-decode-enable-radix-cache --no-gateway
```

终端 2 等待两个 Worker ready 后运行：

```bash
cd /root/MoonCake_SGlang
source .venv/bin/activate
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
python tools/pd/verify_recompute_batch_gpu.py \
  --prefill 127.0.0.1:30001 --decode 127.0.0.1:30003 \
  --output /tmp/minisgl-p4-gpu-smoke.json
```

使用同一台机器的两张独立 GPU；该入口验证 P/D 服务，不能用 P1 的单卡入口代替。
完整参数以脚本 --help 为准，输出文件不能已存在。
工具必须核验不同 GPU UUID、实际同一批的 v2 描述符和 r=1 输出对照；客户端并发或
多个 batch_size=1 不能通过。不同长度/ratio 的请求并发发送，D 观测保存实际结果，不预设短
输出一定能在 D 上叠成相同并发。该工具是功能验证，不自动判定真实任务质量或净收益。
成功标识为 `GPU_BATCH_SMOKE_PASS`；r=1 和 r<1 两轮均须发现实际多请求 P batch，
r=1 的完整 greedy 输出须与最后执行的准确基线一致。报告保存实际 D 行数，不强制短请求的
D batch_size 也达到客户端并发；quality_gate/performance_gate 继续为 UNASSESSED。

## 本轮本地验证

主要改动文件如下，源目录/交接 schema 与原 A/B workload 定义不变：

| 文件 | P4 改动 |
|---|---|
| `recompute/executor.py`、`attention.py`、`serving.py` | 真正的异长多请求前向、独立选择/因果遮罩、一次采样与逐请求写回、批量工作区预算 |
| `disagg/recompute_service.py`、`service.py`、`pool_handoff_service.py` | 整 Prompt 聚合、公平调度、批内取消/失败屏障，以及取消期间源释放重试 |
| `disagg/decode_observation.py` | 实际 Decode 行数、时间加权并发、窗口重置和有界明细 |
| `engine/config.py`、`server/args.py`、`disagg/worker.py`、`launcher.py` | 默认关闭参数、预算与回调透传 |
| `tools/pd/verify_recompute_batch_gpu.py` | 独立真实 batch 门禁、r=1 基线、D 观测和原始证据报告 |
| `tests/core/test_recompute_batch*.py`、`test_recompute_serving_batch.py` | 批量算法、分段 mask、采样/长度推进、工作区与探针判定 |
| `tests/disagg/test_recompute_batch_scheduler.py`、`test_recompute_cancelled_source_release.py`、`test_decode_observation.py` | 公平性、容量、延迟 Event 取消与失败、源额度释放及观测口径 |
| `tests/integration/test_pd_recompute_batch.py` | 真实 SHM 多请求交接、r=1 结果对齐、取消/失败资源回收、D 实际 batch |
| 本文、总方案、P3 说明、README | 当前边界、运行命令与验证记录 |

默认关闭、P1/P3 单请求接口、v1 及旧传输路径继续回归。新增 CPU 小模型验证批内独立选择、
逐层 KV/logits、最后行映射、跨请求因果隔离和异常 Context 恢复；真实 SHM 集成验证多请求交接、
就绪取消、整批失败回收与实际 D batch 观测。测试中的 CPU 模型不等同于 Qwen3 GPU 验证。

修复取消期间源释放重试后，于 2026-12-03 完整重跑，退出码 0：

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
.venv/bin/python -B -m pytest \
  tests/disagg tests/integration tests/core tests/misc tools/pd/bench_ab/tests \
  -q -o addopts='' -p no:cacheprovider
```

```text
1094 passed, 19 skipped, 117 subtests passed in 82.57s (0:01:22)
```

相对 P3 新增 57 项测试。最终日志：`/tmp/minisgl-recompute-p4-20261203-cpu-final.log`；
工作区持久副本：`/home/wty238388/ai-infra/MoonCakeSGlang/work/recompute-p4-20261203/cpu-final.log`。
本机 socket 集成测试在获准的沙箱外执行。AST、文档本地链接、CLI help 与 `git diff --check` 通过。
尚未运行本轮真实 GPU 验证，P5 不自动启动，质量和性能仍需预先确定策略后独立实测。
