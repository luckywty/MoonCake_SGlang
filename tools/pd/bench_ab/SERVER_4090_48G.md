# 2×RTX 4090 48 GiB / Qwen3-8B 的实验配置

依据本次服务器实测制定。入口为 `run_4090_48g.py`；旧 24 GiB 入口和参数保留。
本地只验证 CPU/mock 和命令规划，GPU 性能及完整显存预算仍以本机 E0/smoke 为准。

## 硬件与 CPU/内存绑定

| 资源 | 实测 | 默认设置 |
|---|---|---|
| GPU0 | RTX 4090，49140 MiB；NUMA 3 | B 的 P；A 的第一个 Unified |
| GPU1 | RTX 4090，49140 MiB；NUMA 4 | B 的 D；A 的第二个 Unified |
| 允许的 CPU | `25-30,56-63`，quota 14 vCPU | 两个 worker 各 6 个 CPU，前端/哈希另留 2 个 |
| P CPU / 内存 | node3 CPU 25–30 可用 | CPU 25–30，默认内存 node3 |
| D CPU / 内存 | node4 无允许的 CPU；node7→node4 距离 12 | CPU 56–61（node7），默认内存 node4 |
| 前端与 SHA-256 | CPU 62–63（node7） | A 代理和 B 前端使用同一 CPU 集；hash-workers=2 |
| 历史池 | node3 空闲约 58 GiB，node4 约 62 GiB | 32 GiB 总预算，node3/node4 各约 16 GiB |
| 主机约束 | RAM cgroup 上限 112 GiB；`/dev/shm` 96 GiB 空闲 | E0 重查 RAM、memlock、注册和 NUMA 驻留 |

D 的 CPU 节点是 7，GPU/内存节点是 4，不能把这两个参数混为一谈。
A 分别使用 physcpubind 和 membind；B Launcher 继承两个 worker 的 CPU 并集，
生产 `bind_worker(gpu_node, cpu_node=...)` 再限制各 rank，并按 GPU 节点设置内存策略。
前端及 spawned 哈希进程只使用 62–63，OMP/MKL 线程数仍为 1。

共享段初始化已有 CPU fallback：node4 无可用 CPU 时，可从其他允许 CPU 触页，
但先对内存设置目标 node4 的 set_mempolicy/mbind，再检查全部页的 NUMA 驻留。
这不会将 D 的共享段改放到 CPU node7，也不需要放宽内存绑定。

GPU0↔GPU1 为 SYS，NUMA 3↔4 距离 32；上一台 24 GiB 机器的 GPU 节点距离为 12。
共享池仍会涉及跨节点访问，不能承诺与旧机相同的带宽或将跨机器差异全部归为代码收益。
默认只在 3、4 建池；不因宿主机有 8 个节点就扩大到全部节点，也不将宿主机空闲
内存相加当作容器可用 RAM。所有绑定参数均可覆盖，启动前仍探测真实拓扑并核验。

## 对照与容量

A 保持官方 `9a91cfaf`，2×TP=1 Unified 与 DP 代理。B 为 1P1D，
`shared_pool_handoff + shared_shm`、D HBM Radix、cache_aware/balanced。
两组 BF16、eager、greedy、固定输入 token IDs、ignore_eos 和逐 token SSE 计时。

[官方 Qwen3-8B 配置](https://huggingface.co/Qwen/Qwen3-8B/blob/main/config.json) 为
36 层、8 个 KV heads、head_dim=128：BF16 为 144 KiB/token，每 16-token 页 2.25 MiB。
脚本始终读取实际挂载的 config.json；模型不下载、不复制到系统盘。

E1 主档将每卡 KV 人为限制到约 8 GiB，而不是按 48 GiB 全部开放：

- 3640 页、58240 tokens/卡；A 两卡合计约 16 GiB。
- 48×4096 个前缀 tokens 共 196608 tokens，约 27 GiB，超过 A 合计 KV，且能放入 B 的 32 GiB 池。
- 最长请求为 4096+512 input / 128 output，共 4736 tokens。
- 12 个不同最长请求需 56832 tokens，低于单 D 的 58240-token 容量。因此主档并发为 4/8/12。
- 并发 16/32 单列压力测试；它们可能需要代理排队，不能将容量等待直接解释为缓存效果。

E1 显存占用低于整卡容量是该容量对照的设计。E2 不传 num-pages，使用引擎默认
GPU KV 配额并保存实际页数；它不会继承 E1 的 8 GiB 上限。

两组 Prefill 分块预算均为 8192，可在单个 batch 容纳 8K 突发。B 的内部复制块
设为 128 页，8K Prompt 的 512 页分 4 块连续提交；仍只轮询整任务的完成事件，
不在块之间等待 Decode。固定 staging 为 `2 方向×2 槽×128×2.25 MiB=1152 MiB/卡`，
另外还有索引和有界 gather/scatter 临时张量。生产引擎会扣除 staging 预算。

max-running-requests=64、前端 stream workers=256、D 等待队列上限=64，
排队超时=120 秒。线程池中的大部分线程等待 I/O；哈希进程仍限制为 2，不扩大计算进程池。

## 负载与阶段

| 阶段 | 定义 |
|---|---|
| E0 | 硬件/共享内存预检；A/B 20 条固定短/长输入的 token-ID 一致性门禁 |
| E1 priming | 48 个 4K 前缀各运行一次，每档另有组批热身 |
| E1 正式 | Zipf(s=1)，追加 256–512 随机后缀，固定输出 128；并发 4/8/12，每档 192 请求 |
| E1 到达 | 闭环补发，不指定固定 QPS |
| E2 背景 | 12 路持续 lane，512 input / 512 output，完成后续接 |
| E2 突发 | 4096–8192 input / 64 output，固定 seed 的 Poisson 开环到达 |
| pilot | E0+E2；0/0.25/0.5/1/2/4 QPS，每档 30 秒 |
| full | E0+E1+E2；E2 0/0.5/1/2 QPS，每档注入 120 秒并排空 |
| stress | E1 并发 16/32，每档 128 请求；E2 0/2/4/8 QPS，每档 60 秒 |

0 QPS 仅关闭长输入突发，后台仍持续补发。显存增大不意味着相同 GPU 上的
Prefill 计算吞吐自动翻倍；pilot 的 4 QPS 用于找拐点。若某档积压，应对两组
使用相同的 QPS 调整并将过载档单列，不能只保留对 B 有利的档位。

所有后台 lane 收到第 2 个 token 才开启注入窗口。报告保留绝对延迟、吞吐、失败率、
五段交接计时及本组相对 0 QPS 的退化倍率。低 TPOT 还需结合背景 TTFT、D 有效并发、
代理排队、突发延迟和排空时间解释，不能忽略上游拥塞对实际 Decode 负载的节流。

## 执行命令

先在实际只读挂载目录确认已有 Qwen3-8B 的 config.json、tokenizer 和 safetensors。
以下模型路径为示例，按实际挂载修改；一个终端即可自动完成切组和清理。

先用目标 32 GiB 池冒烟，验证大池分配、两 GPU 注册和生命周期：

```bash
python tools/pd/bench_ab/run_4090_48g.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --official-repo /tmp/minisgl-official-9a91cfaf \
  --stage smoke --dram-gib 32
```

smoke 为 16×128 前缀、16–32 后缀、8 输出、并发4、24 请求；2 路 128/32 背景，
256–512/8 突发，1 QPS、4 秒。E1 KV 128 MiB/卡；默认池 1 GiB，上例覆盖为
32 GiB，以真实检查目标池。该短负载只用于功能验证。

依次运行 pilot、full：

```bash
python tools/pd/bench_ab/run_4090_48g.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --official-repo /tmp/minisgl-official-9a91cfaf \
  --stage pilot

python tools/pd/bench_ab/run_4090_48g.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --official-repo /tmp/minisgl-official-9a91cfaf \
  --stage full
```

若 pilot 显示 2 QPS 已过载，可对 full 显式覆盖 `--burst-qps 0,0.25,0.5,1`。
需要压力测试时另用 `--stage stress`，保留独立结果目录。不同 seed 可重复运行，
并交替 groups 顺序；P95/P99 小样本和单次结果不能代替重复测量。

仅预览命令与预算，不探测 GPU、不创建共享池、不加载权重：

```bash
python tools/pd/bench_ab/run_4090_48g.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B --stage full --dry-run
```

run.json 记录 hardware_profile=`2x4090-48g-numa3-4`、model_profile=`qwen3-8b`、
完整 CPU/NUMA、资源计划及工作负载；报告也显示真实 KV/token 与复制块大小。
旧的 24 GiB 档位仍用 run_4090_24g.py。实机验收需同步本次脚本和已提交的交接修复，
核心源码的干净检查保留。
