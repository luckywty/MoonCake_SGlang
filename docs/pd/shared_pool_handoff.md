# 单机共享 KV 池解耦交接

`--pd-transfer-backend shared_pool_handoff --pd-dram-cache-mode shared_shm`
显式启用新模式。默认启动参数仍使用原有路径；`tcp`、`shm_dram`、Mooncake
`gpu_direct/host_dram` 的 reserve-first 协议、ticket 和 wire version 保留。
新模式要求 P、代理、D 使用此版本的代码，同机、同共享池、同模型、布局和哈希域。

## 交接流程

```mermaid
sequenceDiagram
    participant Proxy as 代理
    participant P as Prefill GPU
    participant Pool as shared_shm 与目录
    participant D as Decode GPU
    Proxy->>P: prefill_to_shared_pool
    P->>Pool: 整请求 credit；复用页 pin；缺失页/尾页 grant
    P->>P: 恢复前缀，计算 Prefill 和首 token
    P->>Pool: 缺失整页和尾页 D2H
    P->>Pool: Barrier 1 完成，commit_and_pin
    P-->>Proxy: HandoffDescriptor
    Proxy->>Pool: adopt，接管清理责任
    Note over Proxy: 立即输出首 token
    Proxy->>D: admit_from_shared_pool（busy 时有界退避）
    D->>D: 实际 Radix 匹配、锁定、预留缺失/输出页
    D->>Pool: 独立 reader claim，复核 generation/READY
    Pool->>D: install_stream 批量 H2D，跳过 GPU 命中前缀
    D->>Pool: Barrier 2 完成，释放交接 pin/reader/临时尾页
    D-->>Proxy: installed，然后第 2..N token
```

P 不向 D 请求 reserve，也不创建 relay 段、逐层 ticket、发送器轮询任务。
P 对整个 Prompt 的共享池额度进行原子预留，随后才开始计算；这样在复用页已经
被 pin 后，不会因只拿到一部分缺失页而互相等待。该预留不占用 D 的 GPU 预算。

整页使用现有前缀哈希和 `SharedPage(page_hash,numa_id,slot_id,generation)`。
P 从共享池恢复的前缀页在整个 Prefill 过程中持续保护，交接时复用原槽位，不重新
D2H。即使 P 自身 GPU Radix 命中，也会复用共享池中已存在的 READY 页。
P 为采样 logits 仍需计算最后至少一个 token；整页缓存命中不会省略这个计算。

尾段为 1..page_size-1 个 token（默认页大小 16）。它复用同一 NUMA 池的物理槽位，
按 transfer_id 归属；不进入前缀哈希目录和 lookup 快照。只搬运有效 token 的紧凑
全层 KV。尾段也经过两个 CUDA Event 屏障，D 安装完成后立即归还。

`PoolCopyTask.progress()` 一次将整请求交给每个 Worker 的单线程提交器，复用
现有有界 GPU page buffers/events。提交器按 `--pd-dram-batch-pages` 分块，
在专用 CUDA stream 上连续提交所有块，并按流顺序复用 staging；不再每搬
8 页就等待一次 Decode/Prefill 循环。8K、512 页的任务在有空槽且提交/事件已完成时，
只需两次 progress（提交、完成确认）；排队或 DMA 未完成时可继续非阻塞 query，
轮数不再随页数增长。整条 P→D 链路仍包含必要的目录 RPC 和 token-table 屏障。

依赖 event 在服务线程创建任务时、提交后续计算之前记录（即使 staging 暂满）；提交线程只 wait 此 event，
避免意外等待下一条长 Prefill。一次任务的末尾只记录一个完成 event，部分提交
失败或取消也必须等该 event 后才归还 staging/页引用；事件无法确认时仍退休 Worker。
不为每条 8K 请求额外分配 1.125 GiB staging，24 GiB 卡继续使用现有空间预算。

整页通过跨层 `index_select/index_copy_` 合批，尾页也一次处理所有层。
连续 NUMA 槽位使用 `cudaMemcpy2DAsync` 合并 DMA，跳过各槽独立的 256-byte
头部；分散槽位按连续物理 run 拷贝，最坏仍可能一页一个 run，不跨越未持有的槽位。
元数据 generation/state 检查仍为逐页，数据提交不再有 pages×layers 的 Python 循环。

新模式在等待 GPU forward 完成时以约 0.5 ms 间隔 query，并推进已完成交接的
目录 RPC、描述符、adoption 和 D 安装；保持服务线程唯一修改调度器，取消不在
当前计算结束前释放该批次的页。旧模式保留原计算等待方式。Decode 本身仍需等本步
采样结果才提交下一步，本改动没有实现官方 overlap scheduler。

D 的预算由实际锁定的 GPU Radix 前缀计算。busy 发生在 reader claim 之前，因而
重试不会重复加载 KV。每次准入使用独立 multiplex attempt_id；原 transfer_id
保持不变，成功接纳后才进入 D 的去重表。D 不再重复 offload P 已提交的 Prompt
整页；包含 Decode 新计算 token 的完整页/接缝页仍可由现有异步历史缓存保存。

## 所有权、容量与取消

目录 `commit_and_pin` 在同一锁内将新页置 READY 并增加交接引用。已命中的页在
授予额度时就受保护；提交期间不存在 READY 已发布但尚未 pin 的淘汰窗口。
代理通过随机 handoff_pin_token 接管责任，P 只在收到 adoption ack 后退休。

D 持有独立 reader 引用。代理的 finally 在正常完成、排队超时、D 错误、取消时
均释放交接 token；如果 D 的 H2D 还在进行，reader 引用会继续保护槽位。
Barrier 2 就绪后 D 同时撤销自己的 reader 与剩余交接 pin，立即归还尾页，
无需等待整个 Decode 结束。重复释放幂等，晚到的 P 取消不能撤销代理已接管的引用。

socket 断开不证明 DMA 完成。进程仍存活时保留未排空引用；确认进程死亡，或
本地 event 完成后显式释放，才回收。metadata 回执或 CUDA completion 无法确认
时 Worker 退出，依靠进程退出边界回收，不能用超时强行覆盖正在被 DMA 使用的页。

`--pd-handoff-pin-fraction` 默认 0.5。目录按整个请求的页数（包括尾槽）计费，
复用页也计费，因此上限保守地覆盖实际被 handoff 保护的物理页。额度不足时 P
短退避，等待 D 安装并释放；单个请求超过水位容量会明确报错，需增大共享池。
普通历史缓存引用和 STAGED 写页仍不能被淘汰。LRU 使用全局/各 NUMA 的
OrderedDict，仅收录 READY 且 refcount=0 的页；LFU 使用带惰性衰减的堆索引，
不逐次扫描全表。health 的页状态计数按状态变更增量更新，只有 health RPC 返回统计。

## 参数和启动

代理参数（Launcher、gateway、client CLI 及 A/B 总控均可使用）：

| 参数 | 默认值 | 作用 |
|---|---|---|
| `--pd-handoff-queue-timeout` | 120 秒 | 取得首 token 后等待 D 接纳的总时限 |
| `--pd-handoff-backoff-ms` | 10 ms | busy 重试间隔，等待可被取消 |
| `--pd-handoff-queue-size` | max_inflight_requests | 同时等待 D 的上限；满则报错并释放 pin |
| `--pd-stream-workers` | max(64, 2*max_inflight_requests) | HTTP 前端的显式流式阻塞线程池，独立于健康探活默认线程池 |
| `--pd-handoff-pin-fraction` | 0.5 | Launcher 上的主机共享池 handoff 水位 |

独立启动（模型直接读取只读挂载，无权重复制）：

```bash
PYTHONPATH=python python -m minisgl.disagg.launcher \
  --model-path /root/fshare/models/Qwen/Qwen3-8B --dtype bfloat16 \
  --num-prefill-workers 1 --num-decode-workers 1 \
  --prefill-gpus 0 --decode-gpus 1 \
  --pd-transfer-backend shared_pool_handoff --pd-dram-cache-mode shared_shm \
  --pd-dram-cache-bytes 34359738368 --pd-max-registered-bytes 34359803904 \
  --pd-handoff-pin-fraction 0.5 --pd-handoff-queue-timeout 120 \
  --routing-policy cache_aware --affinity-mode balanced \
  --disaggregation-decode-enable-radix-cache --cuda-graph-max-bs 0
```

新模式不需要 `--pd-shm-manifest`。历史池的 NUMA inventory、per-node budget、
memlock、first-touch、注册和退出清理继续复用 shared_shm 的 Launcher 实现。

A/B 冒烟（仍只有 A、B 两组，显式改变 B 的交接模式）：

```bash
python tools/pd/bench_ab/run_all.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --official-repo /tmp/minisgl-official-9a91cfaf \
  --experiments e0,e1,e2 --groups a,b --hash-workers 2 \
  --b-transfer-mode shared_pool_handoff --smoke
```

去掉 `--smoke` 即使用原有完整负载。旧命令不加 `--b-transfer-mode` 时继续使用
`shm_dram`。总控记录实际模式并在就绪探活时核验；新模式空间预算只计历史池，
不计 relay。实机运行前需要将当前代码提交，遵守 A/B runner 原有的干净源码门禁。

## 五段计时与验收

所有时长由各段所在进程的 monotonic clock 计算为秒，不跨进程相减。
生产 gateway 返回/记录 `pd_timings`；原始 token 前端发送独立 timing SSE 事件，
不将其计作输出 token。JSONL 保存以下同名字段，CSV/Markdown 汇总分位数。

| 字段 | 起止范围 |
|---|---|
| `t_p_prefill` | P 接纳请求至算出首 token；含 P 侧 hash、额度等待、前缀恢复、组批等待及 Prefill |
| `t_p_d2h_commit` | 首 token 算出至缺失页/尾页完成 D2H 并收到原子提交回执 |
| `t_proxy_d_queue` | 代理开始申请 D 至收到 admitted；含 busy 退避及准入 RPC，不含 H2D |
| `t_d_h2d_install` | D 成功预留至 Barrier 2 就绪；含目录 claim、批量 H2D 和 token table 安装 |
| `t_d_step2` | 安装完成、进入 Decode 队列至第 2 个输出 token 算出 |

TCP 控制连接启用 TCP_NODELAY；生产 multiplex 输出使用 socketpair 通知唤醒，
替代每条消息的固定 5 ms 轮询。准入也可在等待当前 forward 的期间被处理。
`pd_admission` 结构化日志按 request_id 记录 attempts、busy、rpc_s、backoff_s、
queue_s，用于区分“0.5 QPS 首个 ITL 尖刺”来自 busy 重试还是 RPC/安装等待。
汇总中的 t_proxy_d_queue 仍保留原定义，不把有成功回执的 RPC 耗时记为零。

已完成阶段也保留在失败请求中，分阶段样本数写入 CSV；未执行阶段为空，不补零。
单输出 token 或首 token EOS 的请求不启动 D。客户端背压、网络、目录释放等
阶段间开销不完全包含在五段内，因此它们不保证恰好相加等于 E2E。

CPU 回归：

```bash
.venv/bin/python -B -m pytest \
  tests/disagg tests/integration tests/core tests/misc tools/pd/bench_ab/tests \
  -q -o addopts='' -p no:cacheprovider
```

测试使用真实共享段/目录、CPU 参考 Attention 和生产直连/复用控制连接，覆盖
16 对齐及尾页、DRAM 命中无重复 D2H、D Radix 跳过、busy 重试、超时/取消、
延迟 Event 屏障、4K/8K 整请求提交、BF16 位级往返、二维 DMA 的头部保护、
长计算期间提交/退休与取消保护、15,000 页目录和流线程池隔离。GPU 吞吐与真实 CUDA/NUMA
性能仍需上述实机 E0/E1/E2 验证，CPU Event 门禁不代替 GPU 验收。
