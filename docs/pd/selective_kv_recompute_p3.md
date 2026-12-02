# P3：v2 交接、能力协商与单请求服务接入

更新日期：2026-12-02（Asia/Shanghai）。用户明确授权在 P2 基础上实施 P3。
功能默认关闭，P1 质量仍为 UNASSESSED；本阶段的 CPU 回归不构成双 GPU、模型质量或性能验收。
P2 的未提交成果保留在同一工作区；本阶段不自动提交、推送或部署。

后续状态：用户已报告远端 `GPU_SMOKE_PASS`，完整 JSON 尚未归档，并已授权 P4。
本文保留 P3 交付时的单请求边界和测试记录；当前多请求实现与新验收命令见
[P4 说明](selective_kv_recompute_p4.md)，不把单条 PASS 扩大为质量/净收益或全部故障场景验收。

## 已接入的路径

```text
代理校验 P/D/目录能力
  → P 有界非前缀查找 → 原子 source/output grant → 完整私有 GPU 页
  → 共享素材批量 H2D 完成 → 立即异步释放源 grant
  → 私有 K re-RoPE → 单请求完整 Prompt 选择性前向和一次采样
  → 最终实际使用的 KV D2H → Barrier 1 → commit_and_pin
  → v2 REQUEST_ONLY 描述符 → 代理 adopt 并返回首 token
  → D 不匹配 Radix，预留完整上下文及输出预算 → v2 目录核验
  → 最终 KV H2D + token table 安装 → Barrier 2 → 回收全部临时 DRAM 页
  → D 继续生成并在结束时释放私有 GPU 页
```

目录 grant 保存原始 Prompt、cache_policy、逐页用途及算法版本；D claim v2 时与这些记录逐项
核对，还检查模型域、主机、共享池和实际布局。v1 claim 不能读取 REQUEST_ONLY grant。
新 v2 描述符增加 `cache_policy`、`page_kinds`、`recompute_policy_version` 和独立版本化
`diagnostics`；原 v1 严格解析、未知字段拒绝、五段 timing 白名单均保留。

P/D health、capabilities 和目录 `handoff_capabilities` 分别公布能力。代理在 P 请求前校验
完整组合，服务启动检查目录能力，D 在 GPU 分配/DMA 前拒绝未知版本或未启用的 v2。
普通请求继续使用 v1；显式请求重算且协商成功时可接收明确的 v1 准确回退。

## 执行范围与隔离

首版服务执行限制为单请求、h=0、整 Prompt、dense Qwen3、BF16、TP=1、eager、FlashInfer fa2、
无 RoPE scaling、物理页 16 tokens。最多 8192 tokens，同时不能超过实际 `max_extend_tokens`
预算。长请求或无足够命中在取得源 grant 前回退到原准确路径；来源 claim 明确拒绝时也可准确
回退。metadata 所有权未知、GPU 完成状态未知时不透明重放，保留引用并退休 Worker。

单请求完整私有页只预分配一次，不调用 PrefillAdder/allocate_paged 再次分配同一行。
P1 执行器借用现有 Engine 权重、Context、FlashInfer float workspace 和 sampler，不加载第二份
模型。独立阶段 Context 由 finally 恢复；每个完整 Prefill 仅采样和推进长度一次。
Layer 0/检查 Layer 1 全量写入新 KV，后续层沿用同一个 S，保留必算 miss/最后 token。

额外工作区在 Engine GPU KV 规划前扣除，默认 512 MiB，低于基于模型/长度计算的下界时拒绝
启动。这是预算估计，不是激活峰值承诺。实际预扣量在 health.recompute_workspace_bytes 中记录。
素材恢复继续使用现有有界跨层 PoolCopyTask；不是 LMCache native plan 的重写，也未实现层间
恢复与模型计算重叠。恢复完成状态和新 forward 启动分离，等待其他计算时仍能推进已完成 H2D
的源额度释放。

REQUEST_ONLY 在整个请求及 Decode 生命周期保持不变：

- P/D 结束时 discard 私有页，不发布准确 Radix。
- D 准入不复用准确 Radix；安装结束不执行 rebind。
- 实时和结束清理触发的 DRAM offload 都拒绝近似请求。
- CacheManager 的统一发布入口拒绝 REQUEST_ONLY；源登记只接受准确普通 READY 页。
- 原准确素材及其它请求的引用不受近似请求结束影响。

H2D 源 grant 与输出 handoff token 分别排空。取消先停止后续提交，再等待已提交复制、计算、
最终 D2H 和安装事件；socket 断开仍不是 GPU 完成证明。代理取消不能提前撤销 D 已取得的 reader。

v2 diagnostics 使用 schema version 1；metrics 包含 matched_tokens、selected_tokens、
relocated_matches、ratio，timings 包含 source_restore_ms 和 relocate_forward_sample_ms。
这些细分计时是服务阶段墙钟，不能直接解释为纯 PCIe 或纯 GPU 算力耗时。
未融合的准确回退保持 v1，原因保存在 P 请求上下文，不扩展旧 v1 描述符字段。

## 启用与远端双 GPU smoke

以下是一组小输入功能验证配置，使用两张独立 GPU；可在两张标准 24 GB RTX 4090 上运行。
源及目标只有 256/277 tokens，输出 8 tokens；不复用原 A/B 的压力参数或显存配置。
NUMA、CPU 绑定、/dev/shm、memlock 和挂载路径沿用服务器实际拓扑检查，不复制模型权重。

在远端已有 GPU 环境中，启动一个新池：

```bash
cd /root/MoonCake_SGlang
source .venv/bin/activate
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
python -m minisgl.disagg.launcher \
  --model /root/fshare/models/Qwen/Qwen3-8B \
  --num-prefill-workers 1 --num-decode-workers 1 \
  --prefill-gpus 0 --decode-gpus 1 \
  --base-control-port 30001 --base-mooncake-port 30101 \
  --pd-transfer-backend shared_pool_handoff \
  --pd-dram-cache-mode shared_shm --pd-dram-cache-bytes 4294967296 \
  --pd-max-registered-bytes 4294967296 \
  --pd-enable-selective-recompute --pd-recompute-workspace-mib 512 \
  --dtype bfloat16 --page-size 16 --attention-backend fi \
  --max-seq-len-override 1024 --max-extend-length 512 \
  --max-running-requests 4 --num-pages 512 \
  --disaggregation-decode-enable-radix-cache --no-gateway
```

按当前 launcher 的 `base_control_port + 2*index`，P 为 30001，D 为 30003。
此配置只是待实机验证的运行入口；本地没有加载 Qwen3 权重或验证 24 GB 的实际峰值。

另一终端运行：

```bash
cd /root/MoonCake_SGlang
source .venv/bin/activate
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
python tools/pd/verify_recompute_handoff_gpu.py \
  --prefill 127.0.0.1:30001 --decode 127.0.0.1:30003 \
  --output /tmp/minisgl-p3-gpu-smoke.json
```

输出文件不能已存在。使用新建的干净池或未用过的 `--seed`，避免以前的准确目标素材干扰
非前缀验证。脚本依次执行：source 256-token 准确预填充，前插 16/尾加 5 的 target r=1、
r=0.15，最后运行准确 target 对照；输入全部是固定原始 token IDs，不重新分词。

只有以下条件全部满足才输出 `GPU_SMOKE_PASS`：P/D 均为 CUDA 且 GPU UUID 不同；能力及模型域
匹配；两个重算请求实际收到 v2/REQUEST_ONLY，且 relocated_matches>=1；严格输出长度通过；
r=1 完整 greedy 输出与准确 Prefill/Decode 一致。v1 回退、CPU/mock 或同位置素材不能冒充通过。
报告保存原始 IDs、实际描述符、逐 token 客户端时间、版本及前后 health，错误返回非零。

GPU_SMOKE_PASS 仍不认证 r<1 真实任务质量或 TTFT 净收益，quality_gate/performance_gate 均为
UNASSESSED。原 E0 和 full A/B 定义保持独立。P4 组批、性能优化和有标签质量门禁不属于本轮。

## 本轮验证记录

主要修改位置：

| 文件/模块 | 交付 |
|---|---|
| `disagg/pool_handoff_protocol.py`、`shared_handoff_directory.py` | 严格 v2、能力、页用途/策略目录绑定及安全 claim |
| `disagg/recompute_protocol.py`、`client.py`、`routed_client.py`、`pool_handoff_client.py` | 显式请求策略、客户端 CLI、代理能力校验及 v1/v2 分派 |
| `disagg/recompute_service.py`、`pool_handoff_service.py` | 源恢复/提前释放、私有页、服务状态机和最终 KV 交接 |
| `recompute/serving.py`、`disagg/worker.py` | 复用 Engine 的单请求执行器与启动支持检查/工作区预扣 |
| `core.py`、`scheduler/cache.py`、`disagg/*dram*` | 请求策略、Radix 与全部实时/最终历史 offload 入口隔离 |
| `engine/config.py`、`server/args.py`、`disagg/launcher.py` | 默认关闭配置及集群透传 |
| `tools/pd/verify_recompute_handoff_gpu.py` | 待远端执行的独立 GPU 功能 smoke |

P2 索引和目录成果保留；`shared_fragment_directory.py` 增加了与 v2 一致的策略/页用途记录。

完整 CPU 回归命令与 P2 相同：

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
.venv/bin/python -B -m pytest \
  tests/disagg tests/integration tests/core tests/misc tools/pd/bench_ab/tests \
  -q -o addopts='' -p no:cacheprovider
```

2026-12-02 完整回归退出码 0：

```text
1037 passed, 19 skipped, 117 subtests passed in 85.70s (0:01:25)
```

日志：`/tmp/minisgl-recompute-p3-20261202-cpu-final.log`。相对 P2 的 946 项，本阶段新增 91 项，
覆盖严格协议/反降级、能力协商、缓存策略与最终 offload、单次执行/采样/长度推进、工作区、
源释放进度、行准备失败回收、真实 SHM 交接及取消/前向失败、GPU smoke 的失败判定。
端到端测试用 CPU 模型和故意改变的最终 KV 检验 D 安装身份；小 Qwen CPU 执行器测试另验证
算法与阶段上下文。均不能代替真实 Qwen3-8B GPU 测试。

测试先确认缺少接口/隔离会失败，再实现修复。端到端与最终 offload 专项实测为 23 passed。
首轮完整回归为 1 failed、1036 passed：新增设备身份采集在功能关闭时触发了额外 CUDA 查询，
使旧 CPU 模拟测试失败；已限定为显式启用 P3 时查询，针对性 6 项通过，再完成上述完整重跑。
首轮日志保留在 `/tmp/minisgl-recompute-p3-20261202-cpu-initial-full.log`。

AST、文档本地链接、CLI help 和 `git diff --check` 通过。本轮没有加载本地模型权重、没有远端
GPU 实测，没有修改原 A/B 工作负载定义。P3 工程实现/CPU 检查已交付，双 GPU 功能验收仍待运行；
P4 不自动启动，近似质量和净收益仍为 UNASSESSED。
