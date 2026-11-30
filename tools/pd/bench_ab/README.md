# 官方 Mini-SGLang 与共享 KV P/D 的实机 A/B

当前双卡 48 GiB 4090 / Qwen3-8B 入口为 `run_4090_48g.py`，见
[48 GiB 服务器实验设计](SERVER_4090_48G.md)：GPU NUMA 3/4、CPU NUMA 3/7，
E1 8 GiB/卡、48 个前缀、并发 4/8/12；共享池 32 GiB、内部复制块 128 页。
D 所在的 GPU NUMA 4 没有允许的 CPU，不能将 D CPU 也绑定到 4。

此前 24 GiB 服务器（EPYC 7543、GPU NUMA 2/0）的实测配置与
`run_4090_24g.py` 冒烟/摸底/主档入口见 [新服务器实验设计](SERVER_4090_24G.md)。
该入口现在默认使用 Qwen3-4B 参数档位（E1 4 GiB/卡、24 个前缀，E2 12 路背景）；
内部复制块为 64 页，固定 GPU staging 576 MiB/卡，仍异步提交整请求。
原 8B 参数用 `--model-profile qwen3-8b` 重放。`--model-path` 始终传入实际模型挂载，
4B 的 KV 大小仍读取 config.json，不能按权重参数量减半。下面的通用 run_all
保留原先的默认值，不随模型档位切换。

仅有两组，不包含 A2/B2。压测脚本本身不运行时修改推理引擎、Scheduler、KV Cache 或生产控制协议。
模型始终从 `--model-path` 指定的现有挂载目录加载；不下载、不复制权重。

| 组 | 推理与前端 | 执行和缓存 |
|---|---|---|
| A | 官方 `9a91cfafe754aa85daee49998176275667eb58f2`；每 GPU 一个原始 TP=1 Scheduler；异步 DP HTTP/SSE 代理 | BF16、`fi`、page-size 16、eager、GPU Radix；代理支持 least-inflight/round-robin |
| B | 当前项目 GPU0=P、GPU1=D；生产 Launcher/WorkerService；真实 RoutedPDClient | `shm_dram + shared_shm`、D GPU Radix 开启、`cache_aware/balanced`、eager |

新增 `--b-transfer-mode shared_pool_handoff` 可显式将 B 切到 P→共享池→D 模式，
取消 D 提前 reserve 和逐层 relay；默认仍为 `shm_dram`。完整流程、五段计时和
独立启动命令见 [共享池交接文档](../../../docs/pd/shared_pool_handoff.md)。
总控另接受 `--pd-handoff-pin-fraction`、`--pd-handoff-queue-timeout`、
`--pd-handoff-backoff-ms`、`--pd-handoff-queue-size`、`--pd-stream-workers`。
模式保存在 run.json 并显示于报告，不能把不同模式的结果混作同一配置。

## 为什么需要 token_server.py

已核对固定官方提交的 `server/launch.py`、`server/args.py`、`server/api_server.py`、
`scheduler/io.py`、`message/backend.py`、`message/tokenizer.py`，以及当前项目的 Launcher、
cluster_config、SHM/历史池/路由/组批文档和两个真实预检脚本。

官方 `/v1/chat/completions` 接收文本或 messages，SSE 仅暴露文本 delta；非流式 usage 也没有真实 token 数。
因此不能直接用原生 HTTP 做精确 token-ID 对照，也不能把文本片段数量当 token 数。
参考源码：[官方 HTTP/SSE 定义](https://github.com/sgl-project/mini-sglang/blob/9a91cfafe754aa85daee49998176275667eb58f2/python/minisgl/server/api_server.py)。

实验目录中的薄适配层提供相同的 raw-token HTTP/SSE 接口：

- A 调用官方 `parse_args()` 和原始 `_run_scheduler()`；通过官方 `UserMsg` / `DetokenizeMsg` ZMQ 接口提交与接收原始 IDs。
  不替换前向、调度、分页或 Radix 逻辑，也不经过文本解码再分词。原生文本 HTTP 前端不进入本实验。
  固定官方版本的 overlap 可能在倒数第二条结果就设置 `finished=True`，此时最后一个真实 ID 仍在队列中。
  适配层保持原始 `max_tokens=N`，收齐 N 个实际 ID 后结束；不增加生成预算、不补造 token，缺失结果仍报错。
- B 由原始 Launcher 以 `--no-gateway` 启动两个 Worker；实验前端调用真实 `RoutedPDClient`。
  原始 IDs 的 SHA-256 哈希在 spawned `ProcessPoolExecutor(max_workers=2)` 完成，可用 `--hash-workers 3/4` 覆盖。
  CPU/内存亲和在初始化前设置，CPU 节点与 GPU NUMA 身份分别处理。
- A 保留官方默认的 CPU/GPU 调度重叠；B 使用当前 split 调度循环。两组关闭 CUDA Graph。
  这是所定义两套系统的比较，不是调度重叠机制的单变量消融。

输入是 tokenizer 普通词表中的固定整数 ID，严格控制长度，绕过 chat template/thinking 模式选择。
两组均为 `temperature=0`、`ignore_eos=True`；包括采样到的 EOS 在内，输出数量必须等于请求值。
HTTP `request_id` 使用带连字符的小写规范 UUID，与真实 P/D `StartRequest` 校验一致；客户端统一用 `str(uuid4())` 生成。

## 先运行 smoke

在租机仓库根目录执行。需要已有 GPU 推理环境，以及已有的 FastAPI、Uvicorn、PyZMQ、Transformers 等依赖。
HTTP 客户端使用标准库 asyncio，无需额外安装 aiohttp/httpx。

```bash
cd /root/MoonCake_SGlang
source /root/.venv/bin/activate
export PATH="/root/.venv/bin:/usr/local/cuda/bin:$PATH"

PYTHONDONTWRITEBYTECODE=1 /root/.venv/bin/python tools/pd/bench_ab/run_all.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --official-repo /tmp/minisgl-official-9a91cfaf \
  --experiments e0,e1,e2 --groups a,b --smoke
```

`--gpu-numa-nodes` 是对真实 sysfs 结果的断言，不伪造 GPU 身份；不要复制旧机器的节点编号。
未提供时自动探测。CPU 未指定时选择 cpuset 内可用节点；历史池默认使用允许的内存节点。

若 `--official-repo` 不存在，使用本地 Git 对象创建固定提交的 detached worktree，仅导出代码，不联网。
若目录已存在，必须是该准确 SHA 的干净 checkout。每个子进程重设 PYTHONPATH 并核对实际 minisgl 导入路径，避免 editable 安装串组。
`minisgl` 是 PEP 420 命名空间包，`__file__` 可以为 None；此时核对 `__path__` 的首个搜索目录，不能仅判断目标目录是否在列表中。
当前项目的 `python/` 若有未提交修改则拒绝执行；本目录的未提交实验脚本可以运行。

Smoke 保留两个 GPU、两个组、两个真实 SHM 预检和 20 条一致性用例，缩短性能负载：

| 项目 | 完整模式 | Smoke |
|---|---|---|
| E0 输入/输出 | 10 条短输入＋10 条 1K–4K 输入，16 输出 | 10 条短输入＋10 条 128–256 输入，8 输出 |
| E1 | 24×4096 前缀；256–512 后缀；128 输出；并发 4/8/16；每档 96 请求 | 24×128 前缀；16–32 后缀；8 输出；并发 4；24 请求 |
| E1 每卡 KV / B 历史池 | 约 5 GiB / 32 GiB | 约 128 MiB / 1 GiB |
| E2 | 12 路 512/512 背景；4096–8192/64 突发；0.5/1/2 QPS；每档 60 秒 | 2 路 128/32 背景；256–512/8 突发；1 QPS；4 秒 |

Smoke 只检查流程，不作为性能结论。真实注册、严格 NUMA 驻留及模型数值/性能是否通过，以此次服务器生成的证据为准。

## 完整模式与成本控制

去掉 `--smoke` 即使用完整定义。可先只运行 E0，再分实验运行；每次使用新输出目录。

```bash
/root/.venv/bin/python tools/pd/bench_ab/run_all.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --official-repo /tmp/minisgl-official-9a91cfaf \
  --experiments e0,e1,e2 --groups a,b \
  --dram-gib 32 --e1-hbm-gib 5 --hash-workers 2 \
  --e1-requests 96 --e2-seconds 60 \
  --output-dir /tmp/minisgl-ab-full-NEW
```

`--dram-gib 24` 可降低历史池预算。其他主要选项：`--e1-concurrency 4,8,16`、`--burst-qps 0.5,1,2`、
`--proxy-policy round-robin`、`--timeout 300`、`--startup-timeout 600`。增大样本量和重复完整运行应在 smoke 通过后进行。
默认结果目录为唯一的 `/tmp/minisgl-bench-ab-<UTC>-<id>/`；显式指定的目录必须尚不存在，不覆盖旧报告。

E0 先顺序运行 A/B 的 20 条固定输入，要求 20/20 输出 IDs 完全一致后才开始性能采样。
记录一致率、每条首次分歧的零基下标和两边 token。最后一个 E0 服务尽量复用于 E1，减少模型重载。
`--groups a` 或 `b` 允许单独采集，门禁标为 PARTIAL；省略 e0 时报告标为 NOT_RUN，不能宣称已通过本次一致性检查。

E1 用实际模型布局计算 `bytes_per_token` 和 `--num-pages`。Qwen3-8B 为 147456 B/token 时，
5 GiB 对应 2275 页、36400 tokens/卡，24×4096 输入工作集为 13.5 GiB，超过 A 的两卡 KV 合计。
先执行一次 24 前缀的顺序 priming，再按固定 Zipf(s=1) 顺序追加独立随机后缀并生成。
这是重复前缀负载，不会把每组自行生成的文本拼成不同的下一轮输入。
并发档位按顺序共享逐渐升温的缓存；不在档位间重启或清空历史池，前后状态完整保存。

E1 的 16 路不同上下文可能超过单 D 的 5 GiB 容量。容量失败原样保留且不重试；
该档热身出现容量失败时仍执行正式采样，避免自动跳过高压档位。Priming、基础 JIT 热身或 E2 热身失败会停止实验。
本实验同时开启 B 的 D GPU Radix 与共享历史池，收益应结合恢复计数解释，不能全部归因为 DRAM。

E2 不传 `--num-pages`，两组使用各自引擎默认 HBM 配额，并记录实际分配页数。
先热身背景 batch 和长输入，再等所有背景流收到第 2 个 token，开启固定 Poisson 注入窗口；
这能确保 B 的 D 已完成交接并开始 Decode。
12 个背景 lane 各保持一个 512/512 请求并在结束后立即续接；每 lane 使用相同固定输入，
完成请求数可以随系统速度变化。突发到达时刻、长度与输入 IDs 对 A/B 固定，不随响应完成速度调整。
窗口结束后停止新增请求并排空所有已提交请求。背景 lane 失败后不偷偷替换，记录 `background_broken`。

可用 `--prefix-count`、`--background-streams` 调整工作集和背景 lane 数；
`--burst-qps 0,...` 增加无突发背景基线；`--background-ready-tokens 2` 要求每 lane
收到第二个 token 才启动注入（现在默认如此）。通用入口原有负载尺寸和预算保留，
新机专用入口显式使用新配置。

## E0 与生命周期

E0 记录 `nvidia-smi topo -m`、`numactl -H`、`df -h /dev/shm`、`ulimit -l`、依赖版本、
cpuset/cgroup 配额，以及模型配置哈希和权重文件大小。检查实际历史段＋中转段的总空间和每 Worker 注册预算。
低 memlock 数值单独不判失败，两个真实预检结果才是注册/DMA 门禁。

运行两个现有验证脚本时，历史预检传入实际层数、KV heads、head_dim、页大小；
要求两 GPU 进程同时注册全部段、严格驻留检查通过、每节点有 D2H/H2D 证据，历史恢复 correct=true。
这些是小容量拷贝预检；正式 24–32 GiB 池仍由生产 Launcher 再次严格初始化。

切组时先终止自己启动的前端/Launcher并等待；超时升级终止自己的子进程。
对子进程记录 PID＋启动时间，覆盖 Launcher 创建的独立 session，避免误杀其他任务。
随后要求两个选定 GPU 的 compute PID 列表为空且 `memory.used == 0 MiB`，再清理无使用者的 minisgl SHM 残留。
若驱动空闲时确有固定显存保留，可明确设置 `--idle-memory-mib 64`；记录实际数值，PID 为空的要求仍保留。
SHM 清理先检查同 UID 进程的 maps 和打开的 fd；无法确认或仍有人使用时直接停止，不执行全局通配删除。
请先退出已有手工模型服务；脚本不会关闭不属于本次实验的服务。Ctrl-C/SIGTERM 会进入清理流程。
端口预检查使用 `SO_REUSEADDR` 并实际执行 listen，允许旧连接的 TIME_WAIT，仍拒绝已有监听服务。
冲突错误包含组、端口，以及从 `/proc` 读取的 TCP 状态和可见 PID，无需安装 ss/netstat；不自动终止占用者。

## 输出与计时

| 文件 | 内容 |
|---|---|
| `run.json` | 参数、源版本、模型布局、实际启动顺序、完整命令、实际 KV 页数和前后显存 |
| `e0/hardware.json`、`*.log` | 拓扑、配额、真实双进程 SHM 预检 |
| `e0/tokens_a.json`、`tokens_b.json`、`consistency.json` | 20 条固定输入及原始输出 IDs、一致性门禁 |
| `a/e1/`、`b/e1/`、`a/e2/`、`b/e2/` | 各自的 workload.json、requests.jsonl、phases.json |
| `a-e1/` 等目录 | 服务 stdout/stderr 与启动就绪快照 |
| `report.md`、`metrics.csv`、`cache.csv`、`metrics.json` | A/B 指标、背景/突发分类、缓存计数 |

JSONL 保存 request_id、输入 SHA-256、配方/前缀编号、原始输出 IDs、相对本阶段 monotonic 原点的逐 token 时间、
`ttft`、`itl_list`、`tpot`、`e2e` 和失败详情。无自动重试，失败和部分输出都保留。
Warmup/priming 不进入正式分位数和吞吐；失败始终在尝试数分母，延迟分位数来自成功请求。

- TTFT：首个真实 ID 到达时间减请求开始时间；Poisson 流减**计划到达时刻**，另报 client_lag。
- TPOT：逐请求 `(最后 token 时间 - 首 token 时间)/(实际输出数 - 1)`，包含首 token 到第二 token 的停顿。
- ITL：同请求相邻原始 ID 的到达间隔，不把 HTTP 分块/SSE 文本片段当 token。
- E2 输出两套吞吐：整阶段成功输出/墙钟时间（含建立背景与排空），以及固定注入窗口中的成功输出 tok/s。
  `all` 是背景＋突发合计，不能再次加到两类流的吞吐上。
- 窗口背景 TPOT/ITL 单独报告，使用与注入窗口相交的实际间隔；整请求指标也完整保留。
- 缓存使用新鲜目录 health 和前后 Worker 计数。P 恢复/input 比例有明确分母，**不命名为目录命中率**；
  没有 eligible lookup 分母的 `dram_lookup_hit_rate` 为 null。报告 evictions/full/skipped_pages。

小样本 P95/P99 不代表稳定尾延迟。不同实验/seed/smoke 的目录不自动混合；重复运行可分别比较。
退出码：0 完成，1 门禁/基础设施/清理失败，2 完成但正式采样存在失败请求。

重新汇总已有目录：

```bash
/root/.venv/bin/python tools/pd/bench_ab/summarize.py /tmp/minisgl-bench-ab-REPLACE
```

## CPU 验证和无 GPU 计划预览

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python:tools/pd/bench_ab \
  .venv/bin/python -m pytest tools/pd/bench_ab/tests \
  -q -o addopts='' -p no:cacheprovider --tb=short
```

Mock 测试覆盖代理增量转发、断连/异常释放、HTTP chunked/SSE 跨块解析、真实 ID/EOS 处理、
哈希取消后容量保护、固定前缀/精确长度、Poisson 计划、失败分母、窗口指标、分类报告、
生产 CLI 参数存在性、预算换算、受保护 SHM 清理和 E0 门禁先于性能采样。
另直接执行固定官方提交的 Req、overlap/normal 循环和完成判定逻辑，用 CPU tensor＋模拟前向检查 1/2/8/16/128/512 输出，验证提前完成标记不会少读最后一个 ID。
测试不加载权重、不初始化 CUDA、不运行真实 GPU 验收。

CPU-only `--dry-run` 只读取现有模型 config 和权重文件 stat，生成启动计划；不创建 worktree、进程或共享段。
必须明确提供 NUMA 参数，避免没有硬件时猜测拓扑：

```bash
.venv/bin/python tools/pd/bench_ab/run_all.py \
  --model-path /path/to/existing/model --dry-run \
  --gpu-numa-nodes 3,4 --cpu-numa-nodes 0,4 \
  --history-nodes 0,1,2,3,4,5,6,7
```
