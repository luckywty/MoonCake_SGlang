# P/D 缓存 CPU 回归

验证日期：2026-11-27（Asia/Shanghai）。对应三个功能提交：`5e1e21e`（D Radix 与后缀传输）、
`4d15539`（P 页面哈希索引）、`deb7e11`（P/D DRAM 缓存）。首次补测修改测试、适配器、运行脚本和文档，
未放宽完成凭证校验；后续增加模型容量启动校验、health 参数告警及三方规划限额、统一端口防碰撞。
在 `1899a5d` 上进一步增加显式主通道 Host 中转，覆盖两道 DMA 屏障、混连拒绝及 TE/缓存池隔离。

## 结果与命令

环境：Python 3.12.3、PyTorch 2.9.1+cpu、pytest 9.2.0，无 CUDA。首次补测新增 46 项，
启动期防呆另增 63 项；Host 中转再增 48 项 CPU 回归和 3 项 CUDA 参数化用例。
该阶段扩大集合结果：**404 passed、19 skipped、117 subtests passed、0 failed**；未排除 TCP、HTTP 或逐层 socket 用例。
19 个跳过项需要 CUDA/GPU 环境，其中真实模型对照还需显式配置模型。
JUnit 报告：执行机 `/tmp/minisgl-host-dram-cpu.xml`，不随仓库发布。

### 2026-11-28：shm_dram 实现与验证进度

本轮先在原始 `8d693f8` 快照重跑完整集合，确认 **404 passed、19 skipped、117 subtests passed**。
加入共享中转后端后，完整集合曾通过 **431 passed、19 skipped、117 subtests passed**，
其中新增 27 项覆盖真实 POSIX 段、多 P 进程分区、独立 P/D 进程、逐组安装与槽位循环、
两道 CUDA fence 的 CPU 模拟、取消排空、完成未知保护、NUMA 选路与协议版本。

最终新增用例补至 38 项。之后沙箱内复验：既有配置/协议集合 **107 passed、69 subtests passed**，
新拓扑/路由/启动校验、直连客户端等纯逻辑集合 **19 passed**；Ruff 与 diff whitespace 检查通过。
最后补充的完整前缀命中和 SIGTERM 实际子进程清理用例尚未运行，最终完整集合仍待重跑；
不能把此前 431 的结果当作最终全部新增用例的验收结果。
环境仍为 CPU PyTorch，无 CUDA；没有执行真实双进程 CUDA 注册或 NUMA 带宽验收。

本轮报告在执行机 `/tmp/minisgl-shm-baseline.xml`、`/tmp/minisgl-shm-regression.xml`、
`/tmp/minisgl-shm-final-config.xml`、`/tmp/minisgl-shm-pure-final.xml`。
共享中转参数和真机预检见 [shm_dram 说明](shm_dram.md)。

### 2026-11-28：共享历史 KV 池完整回归

本轮先对 `688378a` 的独立快照运行四目录完整 CPU 集合，实际结果为
**442 passed、19 skipped、117 subtests passed、0 failed**。此前待补跑的完整前缀命中与
SIGTERM 子进程清理用例已在本轮基线中通过，上节保留的是上一轮验证过程记录。

新增 `--pd-dram-cache-mode shared_shm` 后，同一完整集合实际结果为
**477 passed、19 skipped、117 subtests passed、0 failed**，耗时 65.57 秒。
新增 35 项：目录单元测试 10 项、真实 POSIX SHM/UDS 与 CPU KV 集成测试 12 项、
预算/配置/路由测试 13 项。具体文件：

- `tests/disagg/test_shared_dram_directory.py`：动态 NUMA 分配顺序、去重、STAGED 隔离、
  LRU/LFU、引用/ABA/所有者校验、无锁 Hint、并发重复分配、断连隔离。
- `tests/integration/test_pd_shared_history.py`：Decode 历史页复用并减少 Prefill 计算、
  本地满后跨 NUMA 直写/直读、无额外 Host payload 复制、全 pin 时不阻塞 Decode、
  D2H 发布屏障、H2D 取消排空、generation 复核、模型域隔离、回执重放、实际进程退出回收、
  Launcher SIGTERM 删除段/socket/manifest。
- `tests/integration/test_shared_dram_config_routing.py`：加载权重前的容量/身份/几何校验、
  历史池与主 relay/Host TE 的合计注册预算、`/dev/shm` 空间、动态节点预算、
  本地/跨 NUMA 恢复成本及同池配对约束。

环境仍为 Python 3.12.3、PyTorch 2.9.1+cpu、pytest 9.2.0，无 CUDA。报告在执行机
`/tmp/minisgl-shared-history-baseline.xml` 和 `/tmp/minisgl-shared-history-final.xml`，不随仓库发布。
本次改动 Python 文件的 Ruff、Black 格式和 diff whitespace 检查通过。
扩大 Ruff 范围到整个 `disagg` 时仍有未修改文件 `prefix_index.py`、`prompt_prepare.py`
的既有导入排序告警，未顺带修改。

使用下方同一完整回归命令可复验。功能配置、故障边界和新真机预检脚本见
[共享历史池说明](shared_dram_cache.md)。脚本的 `--help` 入口已检查，
真实双进程 CUDA 注册、严格 NUMA 页驻留、跨路 H2D 带宽与端到端模型收益仍未验收。

### 2026-11-29：共享内存异常清理与取消边界

本轮基于 `main / 56e9de5`，先增加故障注入确认边界，再修改已证实的问题。

| 核查项 | 修复前的实际结果 | 处理 |
|---|---|---|
| pin / allocate 在服务端执行后，客户端 receive 超时或断连并重试 | 四个用例均只执行一次目录变更，同一 seq 返回缓存回执；pin 引用能正常归零 | 保留已有 owner/seq 幂等实现，仅补回归 |
| 历史池目录残留临时文件 | `rmdir()` 抛 ENOTEMPTY | 保留未知文件并记录告警，避免退出清理被目录残留打断 |
| relay manifest 为 None / 空串 | `validate_shared_history()` 分别抛 TypeError / IsADirectoryError；`main_registered_budget()` 本身不读取 relay manifest | 在真实读取处补 ValueError；同时确认并修复预算 helper 缺少历史 manifest 时的同类异常 |
| 单段注销、mmap close 或 unlink 失败 | 后续独立资源未尝试清理，注册回滚错误遮盖注册根因 | 逐段尝试后抛首个异常；保留失败段映射/名称供安全重试，注册异常保留为 cause |
| H2D 取消已排干但生产者未结束 | 总超时报错仍指向对端 H2D；发送失败后排队的 Prefill 未及时取消 | 修正超时归因；调度边界尽快停止生产者并 seal，仍等待哨兵及全部 reader；致命异常继续上抛并退出 Worker |

Launcher 在 relay 清理失败后继续关闭独立历史池。若历史目录服务自身尚未成功关闭，
则保留其可能仍被访问的历史映射，待重试处理。所有子进程退出后才开始这些清理，顺序不变。
`_pack`、`shared_dram_controller.py` 的 pending_writes 逻辑和 16 字节槽位头结构均未修改。

新增 30 项 CPU 用例，完整四目录集合实际通过
**507 passed、19 skipped、117 subtests passed、0 failed**，耗时 64.69 秒。
报告：执行机 `/tmp/minisgl-shm-boundary-regression.xml`。
修复前复现报告为 `/tmp/minisgl-shm-boundaries-before.xml`、`/tmp/minisgl-shm-cleanup-before.xml`。
本次改动文件的 Black、Ruff 和 `git diff --check` 均通过。

修改文件清单（以下路径相对仓库根目录）：

- 生产代码：`python/minisgl/disagg/cluster_config.py`、`launcher.py`、`shm_relay_pool.py`、
  `layered_shm.py`、`service.py`。
- 新增测试：`tests/disagg/test_shm_cleanup.py`（12 项，覆盖 relay 与历史池子类）、
  `tests/disagg/test_shm_sender_cancellation.py`（6 项）。
- 扩展测试：`tests/integration/test_pd_cluster_config.py`（新增 3 项）、
  `test_pd_shared_history.py`（新增 4 项）、`test_pd_shm.py`（新增 1 项）、
  `test_shared_dram_config_routing.py`（新增 4 项）。
- 验证记录：本文 `docs/pd/cpu_regression.md`。

仍使用 CPU PyTorch；CUDA 错误通过受控 mock 注入，mmap/UDS/进程等沿用真实 CPU 集成路径。
这些结果不代替实际驱动注销失败、跨 NUMA DMA 或 GPU 性能验收。提交信息以 Git 历史为准。

在项目根目录、已安装测试依赖且允许本机 socket/子进程的环境中运行：

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python python -m pytest -q -o addopts= \
  tests/disagg tests/integration tests/core tests/misc \
  --tb=short --junitxml=/tmp/minisgl-host-dram-cpu.xml
```

本机已有虚拟环境时把 `python` 换成 `.venv/bin/python`。
`TVM_FFI_DISABLE_TORCH_C_DLPACK=1` 禁用 CPU 验证不需要的可选 Torch DLPack JIT。
统一入口也已改为按这四个目录发现测试，后续新增文件会自动纳入：

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 FLUXINFER_TEST_PYTHON=python bash tools/pd/test_phase2.sh
```

## 两个基线失败的修复

两个旧测试在 `4d15539` 已失败，原因都是伪造的完成凭证仍写死 `mooncake-layered-gpu-v2`，
而该版本实现已经使用层组票据/完成协议 v3。实现提前拒绝凭证，测试没有进入预期路径。

| 原用例（`test_pd_layered.py`） | 修复与保留的约束 |
|---|---|
| `test_stale_or_incomplete_certificate_never_releases_another_lease` | 凭证随 `LAYERED_TICKET_VERSION` 构造，继续验证缺少 quiescence 证明不能回收、旧凭证重放不影响新租约、改写已记录的凭证必须拒绝 |
| `test_layered_decode_failure_rolls_back_private_pages[install]` | 使用当前凭证，明确断言安装注入函数调用一次、抛出指定异常，并验证私有页、表行和租约回收 |

另补四种非法 backend 凭证：旧版、未来版本、空值及布尔值。均须继续拒绝，接收缓冲区在获得有效排空证明前不得复用。

本轮补跑此前排除的网络集合时，还发现旧 `test_first_token_eos_short_circuits_decode` 把 D 指向不可达端口，
假定 EOS 请求不连接 D。这与现有 reserve-first 协议冲突。替换后的真实 TCP 用例连接有效 D，
检查 `reserve → prefill → release`、不发送 `prepare/send/commit`、接收 KV 计数不增长，且两端资源回到空闲。

### 2026-11-29：受限 CPU 集合与八节点历史池适配

本轮在 `66f173d` 上修改本地工作区，修复 `mbind` / `set_mempolicy` 的 `maxnode`
参数，按 libnuma 的约定传入掩码容量位数加一。新增独立 Worker CPU 节点配置、
独立历史池节点清单，以及初始化时严格内存策略和整段实际驻留检查。
初始化进程可借用获准 CPU；Worker 没有本地 CPU 时仍须显式配置 CPU 节点。

新增 32 项回归，覆盖节点 0/7/63/64/127/128 的掩码 ABI、错误传播、受限 CPU 集合、
驻留缺失/偏离/不完整、初始化失败关闭映射、CPU 与 GPU 身份分离、Worker 绑定先于
后端创建，以及两节点中转池与八节点历史池同时配置和 CLI/环境变量兼容优先级。

实际执行结果：

- 定向集合 **91 passed**，10.59 秒，含真实本机 UDS/共享内存用例；之后补入两项用例。
- 最终沙箱内扩展集合 **201 passed、2 deselected**，11.08 秒；两项排除的是依赖 UDS 的
  路由参数化用例，它们已包含在前述通过的定向集合中。
- 修改的 Python 文件 Ruff、Black 格式及 `git diff --check` 通过；Launcher、两个 GPU
  预检脚本和 `python -m minisgl` 新参数分派的 `--help` 入口检查通过。

最终沙箱内命令：

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python \
  .venv/bin/python -m pytest \
  tests/disagg/test_numa.py tests/disagg/test_shm_relay_pool.py \
  tests/disagg/test_shm_cleanup.py tests/disagg/test_shm_sender_cancellation.py \
  tests/disagg/test_shared_dram_directory.py \
  tests/integration/test_pd_cluster_config.py \
  tests/integration/test_shared_dram_config_routing.py \
  tests/integration/test_pd_startup_validation.py tests/core tests/misc \
  -k 'not test_router_cost_prefers_p_local_to_shared_prefix_and_keeps_hints_non_authoritative' \
  -q -x -o addopts='' -p no:cacheprovider --tb=short \
  --junitxml=/tmp/minisgl-numa-container-sandbox.xml
```

定向报告为 `/tmp/minisgl-numa-container-targeted.xml`。四目录完整回归的沙箱外运行请求
未获批准，**本轮没有重跑完整集合**；此前的 507 passed、19 skipped 是上一轮结果。
本地仍为 CPU PyTorch；NUMA 系统调用契约和驻留解析有模拟测试，真实八节点 SHM 驻留、
双进程 CUDA 注册及 DMA 须在租机运行 [NUMA 验收命令](numa_container_preflight.md)。

## 覆盖映射

下表数量包含参数化展开，DRAM/路由文件还包含此前已有用例。

| 功能 | 文件 | 关键断言 |
|---|---|---|
| D Radix、后缀边界 | [test_pd_decode_radix.py](../../tests/integration/test_pd_decode_radix.py)，9 项 | 页大小 1/4、开关开/关、多轮生成 KV、最后采样 token 不缓存；实际传输字节数等于 `(N-d_prefix_len)*bytes_per_token`；完整命中不发 payload；并发安装重绑规范页；取消及安装失败后保留共享前缀并可重试 |
| P 页面哈希目录 | [test_pd_prefix_index.py](../../tests/integration/test_pd_prefix_index.py)，26 项 | 固定 SHA-256 向量、域/namespace 隔离、整页边界、真实 Radix 发布/拆分/淘汰；分页冻结快照及追赶、日志溢出、坏增量、重启旧回复、过期/失联、容量与孤儿链；实际路由命中，过期 Hint 强制回到真实计算 |
| 分词/哈希任务边界 | [test_pd_prompt_prepare.py](../../tests/integration/test_pd_prompt_prepare.py)，3 项 | 取消/超时后运行中任务继续占额度、完成后才接纳下一请求、迟到结果不串请求、submit 失败释放额度；不下载 tokenizer 或启动实际准备进程 |
| DRAM 与反向拉取 | [test_pd_dram.py](../../tests/integration/test_pd_dram.py)，25 项 | 标准接缝页、事务提交/取消、延迟 D2H reader、GPU Radix 关闭时 GPU 全归还；单源及最低收益/字节门槛；D DRAM→P 提升不改变 P→D 边界；超时隔离及 TTL fence；新增 LRU/LFU 实际淘汰选择和第二页读超时后的部分前缀续算 |
| 缓存介质成本 | [test_pd_policy.py](../../tests/integration/test_pd_policy.py) | `balanced` 对远端 RDMA+H2D 折算额外成本，同样的命中数量不能直接等同于 HBM 命中 |
| 启动期防呆 | [test_pd_startup_validation.py](../../tests/integration/test_pd_startup_validation.py)，63 项 | 默认 64 MiB 临界值、满页向上对齐、权重/Engine/pinned 池前拒绝无解配置；health 不一致去重告警、缺失字段降级；P/D/Router 三方限额裁剪；全种类跨 Worker 冲突、Host TE 默认偏移、网关冲突、TE 临时端口区间及首个子进程前拒绝 |
| 完成协议与网络 | [test_pd_layered.py](../../tests/integration/test_pd_layered.py)、[test_pd_pipeline.py](../../tests/integration/test_pd_pipeline.py) | 两个旧失败、非法协议下的 reader 保护、真实 socket/两进程续算及 EOS 预留释放 |
| 主通道 Host 中转 | [test_pd_layered.py](../../tests/integration/test_pd_layered.py)、[test_pd_batching.py](../../tests/integration/test_pd_batching.py)、[test_pd_routing.py](../../tests/integration/test_pd_routing.py) | D2H event 完成前禁止提交写、源 HBM 与在途 pinned ring 独立复用、安装 event 前后切片回收、两种客户端混连拒绝、后缀与完整命中、EOS/断连、UNKNOWN/FAILED_DRAINED 隔离、回执只补送一次 |

共享适配器 [pd_cache_reference.py](../../tests/integration/pd_cache_reference.py) 复用真实请求握手、
CacheManager、Radix、页表、MHAKVCache、哈希发布与镜像同步。CPU Radix 测试仅替换原生最长前缀比较原语，
保留树结构、引用、拆分、去重和淘汰实现。输出与独立逐步重算前缀的 CPU attention 参考结果对照。

## 验证边界

真实 TCP/HTTP/跨进程基础集合已运行。新增 D Radix 的 TCP 协议后缀测试使用内存控制通道及 Mock 字节传输；
逐层/DRAM 测试替换 CUDA event、pinned 分配和原生 DMA，并控制延迟、失败和迟到完成。
这些测试验证协议、KV 内容续算和资源所有权，不能证明真实 CUDA 流重叠、RDMA 可见性、TTFT/TPOT 或带宽收益。

配套 Mooncake 的原生编译、GPU 字节对照、跨服务器、多请求压力及进程崩溃后的 reader fence
仍需实机验证，见 [DRAM 验收清单](dram_cache.md#验证与实机验收)。
Host 模式的独立 pinned/CUDA 双流往返也提供 opt-in 检查；CPU 适配器不能证明主 TE 的真实 Host RDMA 或 TPOT，
配置与验收边界见 [Host 中转说明](host_dram_transfer.md)。
