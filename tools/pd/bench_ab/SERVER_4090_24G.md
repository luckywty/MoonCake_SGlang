# EPYC 7543 / 2×4090 24 GiB 的实验配置

依据 2026-11-30 服务器实测输出制定。本地仅完成 CPU/mock 验证，尚未在该服务器运行 GPU 实验。

| 资源 | 实测 | 本配置 |
|---|---|---|
| GPU0 / GPU1 | 各 24564 MiB；CPU NUMA affinity 2 / 0 | GPU0=P、GPU1=D；A 仍为两个独立 Unified |
| NUMA | 8 节点；0↔2 距离 12，到 4–7 距离 32 | 历史池只使用 0、2 |
| CPU | cpuset `1-6,16-23`；quota 14 vCPU | GPU0 worker：16–21；GPU1 worker：1–6；前端/哈希：22–23 |
| RAM | cgroup 上限 112 GiB | 初始历史池 16 GiB，各节点约 8 GiB |
| 节点空闲内存 | node0≈10.7 GiB，node2≈15.0 GiB，随宿主机负载变化 | 不在两个节点各分配 16 GiB；保留初始化余量 |
| `/dev/shm` | 96 GiB | 足够容纳 16 GiB 池，仍执行真实注册/驻留检查 |
| 系统盘 / 模型 | 约 29 GiB 可用；模型位于 `/root/fshare` | 权重继续只读挂载，不复制，不使用 SSD 做 KV 池 |

`numactl -H` 显示的是宿主机 NUMA 内存，不能把各节点容量相加后当作容器的可用 RAM。
本预设的 GPU/CPU NUMA 参数是实际拓扑断言；后续换机器不应继续套用。

## 两组与预算

A 保持官方 `9a91cfaf`、两个 TP=1 Unified、DP 代理。B 使用最新
`shared_pool_handoff + shared_shm`、1P1D、D GPU Radix、cache_aware/balanced。
两组均 BF16、eager、greedy、固定 token IDs、ignore_eos 和相同负载。

每卡从 48 GiB 降为 24 GiB，E1 不继续套用旧机的 5 GiB KV 上限。
主档采用每卡约 3 GiB。Qwen3-8B 的实际布局为 144 KiB/token 时：

- 页大小 16：每页 2.25 MiB，1365 页、21840 tokens/卡。
- 16 个独立 4096-token 前缀：65536 tokens，9 GiB；超过 A 两卡约 6 GiB 的 KV 合计。
- 最长 E1 请求是 4608 input + 128 output，最多 4736 tokens。
- 四个互不共享的最长请求最多需 18944 tokens，低于单 D 的 21840-token 预算。
  因而 1/2/4 是主档，8/16 单列容量压力档。Radix 共享可以进一步降低实际占用。

E2 仍使用引擎默认 GPU KV 配额，不传 num-pages。实际分配页数由启动日志和
Worker health 保存；不能把 E1 的 3 GiB 当成 E2 的预算。

两组的 max-prefill-length 统一为 4096，减小 24 GiB 卡上的长 Prefill 瞬时工作区。
8K 输入会分块执行；此配置与旧机的 8192-token Prefill 预算不同。

显式 CPU 隔离对 A、B 同时生效：A 的两个进程分别 physcpubind 到各自 6 个 CPU；
B Launcher 及子进程继承两个 worker CPU 集合，现有 bind_worker 再与本地 NUMA
CPU 求交。HTTP 前端和 spawned SHA-256 worker 仅使用 22–23。hash-workers=2，
pd-stream-workers=128，OMP_NUM_THREADS=1。没有修改生产推理代码来实现该绑定。

## 负载和到达率

| 项目 | 主档定义 |
|---|---|
| E0 | 原有硬件/共享池预检，以及 20 条固定短/长输入的 A/B token-ID 一致性门禁 |
| E1 预热 | 16 个 4K 前缀分别运行一次；每档另有组批热身 |
| E1 正式 | Zipf(s=1)，追加 256–512 新后缀，生成 128 tokens；并发 1/2/4，每档 192 请求 |
| E1 到达方式 | 闭环，一个请求完成才补下一个；没有固定请求 QPS |
| E2 背景 | 8 个持续 lane，512 input / 512 output；每 lane 完成后续接同一固定输入 |
| E2 突发 | 独立 4096–8192 input / 64 output，Poisson 开环到达 |
| E2 主档 | 突发 QPS=0/0.5/1/2，每档固定注入 120 秒，结束后排空 |

0 QPS 是无外部长 Prefill 突发的背景基线，不是停止背景请求。0.5/1/2 仅指
突发流，平均另提供约 3072/6144/12288 input tokens/s，背景流负载另计。
背景完成请求数会随系统速度变化，这是保持 8 个 lane 的闭环定义。

所有背景 lane 必须先收到第 2 个真实 token，才开始注入窗口。B 的第 1 token 来自
P，第 2 token 才能证明 D 已完成安装并开始 Decode；A 也使用相同的两 token 屏障。
通用 run_all 也默认使用此条件。仅为重放旧方法时可显式改为
`--background-ready-tokens 1`；该设置不能证明 D 已在执行 Decode。

报告同时保留绝对 TTFT/TPOT/ITL、吞吐、失败率、五段交接计时，并增加
本组 `窗口 TPOT P95(当前 QPS) / 窗口 TPOT P95(0 QPS)`。B 只有一个 Decode GPU，
不能只凭绝对 TPOT 判断隔离是否有效，也不能只凭较小的 ITL max 忽略拒绝或排队。

## 从冒烟到正式采样

在已安装项目依赖、包含本次代码的 Python 环境中执行；一个终端即可。
核心 `python/` 修改须先提交并同步，原有干净源码门禁保留。

先用实际 16 GiB 池做冒烟，验证节点空闲内存、memlock、CUDA 注册和生命周期：

```bash
python tools/pd/bench_ab/run_4090_24g.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --official-repo /tmp/minisgl-official-9a91cfaf \
  --stage smoke --dram-gib 16
```

smoke 缩短到 16×128 前缀、16–32 后缀、8 输出、并发4，2 路 128/32 背景和
4 秒的短突发；E1 每卡 KV 约 128 MiB。默认 smoke 池为 1 GiB，上例显式改为
16 GiB 以检查真实目标池的可分配性；该结果仍不用于性能结论。

先做 E2 到达率摸底：

```bash
python tools/pd/bench_ab/run_4090_24g.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --official-repo /tmp/minisgl-official-9a91cfaf \
  --stage pilot
```

pilot 使用完整长度、8 路背景，扫描 0/0.25/0.5/1/2 QPS，每档 30 秒。
先检查两组失败率、background_broken、client_lag 和 B 的 t_proxy_d_queue。
若某档持续积压或出现超时，将该档归入压力测试；正式主档的 QPS 调整必须对
A、B 同时生效。不要仅按有利于某一组的结果选择到达率。

正式运行：

```bash
python tools/pd/bench_ab/run_4090_24g.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --official-repo /tmp/minisgl-official-9a91cfaf \
  --stage full
```

例如 pilot 显示 2 QPS 已过载，可在 full 命令追加 `--burst-qps 0,0.25,0.5,1`。
所有常规参数都可覆盖预设。若节点空闲内存不足以严格建立 16 GiB 池，可明确改为
`--dram-gib 12`，并在后续对照运行中保持相同设置；不自动扩展到远 NUMA 节点。

`--stage stress` 独立扫描 E1 并发8/16（每档96请求），E2 的0/2/4 QPS（每档60秒）。
它用于观察排队、超时及吞吐拐点，与主档分目录，不将其容量效应直接归因于缓存。

有资源时用三个固定 seed 重复 full，例如 20261129、20261130、20261201，并交替
`--groups a,b` 和 `--groups b,a` 减轻顺序影响。各次 P99 不能简单平均为总体 P99；
低到达率、小样本的尾延迟只作观察。新机/新负载/新模式的报告也不能与旧机报告
直接相减，用于声称同一配置的性能提升。

仅预览完整命令、预算和 CPU 掩码，不探测 GPU、不启动模型：

```bash
python tools/pd/bench_ab/run_4090_24g.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B --stage full --dry-run
```

run.json 会保存 hardware_profile、stage、完整工作负载和实际参数。旧模式可通过
`--b-transfer-mode shm_dram` 显式运行，组名仍只有 A/B；不会自动回退到旧传输。
