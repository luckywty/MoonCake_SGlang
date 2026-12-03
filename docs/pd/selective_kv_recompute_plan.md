# Mini-SGLang 非前缀 KV 复用与选择性重计算实现方案

状态：P0/P1/P2 已交付；用户审阅 RTX 4090 实测后明确授权的 P2 索引与目录基础设施保持默认关闭。
P1 质量仍为 `UNASSESSED`；P3 默认关闭单请求实现已交付，用户已报告远端 `GPU_SMOKE_PASS`，
完整 JSON 尚未归档。P4 多请求组批已交付，用户随后报告远端 `GPU_BATCH_SMOKE_PASS` 并授权 P5。
P5 已新增独立系统实验、报告与默认关闭诊断，真实任务质量和净收益仍待远端测量。
更新日期：2026-12-03（Asia/Shanghai）。当前入口与边界见 [P5 说明](selective_kv_recompute_p5.md)，
单请求交接契约见 [P3 说明](selective_kv_recompute_p3.md)。
代码基线：`main / 7a227729e60f1e49edf19d61ef247be5aa3c16fa`。

本方案在当前单机共享 KV 池架构中接入 CacheBlend 类能力：从准确计算产生的历史 KV 中寻找
非前缀文本片段，恢复到 P 的请求私有 GPU 页，选择性重算部分 token，再将最终融合 KV 交给 D。
目标是减少重复文本的 Prefill 计算，在可接受的生成质量下降范围内改善 TTFT。
是否有净收益，需要同时测量额外恢复、融合、交接和排队成本。

首版采用默认关闭的独立功能开关、请求级近似状态和请求专用交接页。普通请求继续使用
现有准确前缀缓存、D Radix 和交接协议；融合请求不向准确缓存发布新增 KV。
P0 交付独立的 config/types/reference、CPU 测试和 FlashInfer GPU 探针，P1 交付单卡离线原型。
P2 增加独立目录扩展 RPC；P3 已提供在线融合、capabilities、服务 CLI 和独立 v2，保留 P/D v1。
P2 的阶段接口见 [P2 说明](selective_kv_recompute_p2.md)，早期章节中的拟定接口须结合后续阶段说明阅读。

## 1 目标与交付范围

首版支持 Qwen3-8B、BF16、TP=1、eager、`shared_pool_handoff + shared_shm`，仅在 P
执行融合。复用 Mini-SGLang 已加载的权重、Q/K Norm、RoPE、投影与 MLP，不增加第二份模型，
不依赖 vLLM 执行器，不复制或下载服务器只读挂载中的模型权重。

物理页仍为 16 tokens，源素材按非重叠的 256-token 块登记；首版查询步长和目标匹配起点均为
16 tokens，优先复用连续页批量 DMA。单卡 GPU 原型先支持整 Prompt 执行；真正的 Chunked
Prefill、层间恢复与计算重叠，以及任意 1-token 非页对齐目标偏移均留到 P6。
功能关闭时，Unified、tcp、shm_dram、Mooncake 和原 shared_pool_handoff 路径保持兼容。

该能力适合相同文本在不同前文、顺序或位置下重复出现的负载。现有 E1 主要验证准确前缀复用，
E2 突发不刻意共享长文本，不能据此预设新增功能会改善当前 P 积压。最新 full 的
`t_p_prefill` 包含等待、准入、恢复和计算；本方案继续要求拆分这些阶段，不将其全部解释为 GPU 计算。

## 2 当前代码约束

| 当前代码 | 已存在的契约 | 实现时的处理 |
|---|---|---|
| [core.py](../../python/minisgl/core.py)、[scheduler.py](../../python/minisgl/scheduler/scheduler.py) | `cached_len` 表示连续前缀，Query 位置为 `[cached_len, device_len)` | 单独保存非前缀计划和稀疏 Query 元数据，保留原字段语义 |
| [prefill.py](../../python/minisgl/scheduler/prefill.py) | 同批剩余 token budget 不足时将请求切为 `ChunkedReq` | 首版增加完整容纳请求的调度分支，不能仅检查单请求长度 |
| [attention.py](../../python/minisgl/layers/attention.py) | QKV split → Q/K Norm → RoPE → backend | 在覆盖旧 K 前、相同 Norm/RoPE 阶段比较新旧 K |
| [fi.py](../../python/minisgl/attention/fi.py) | 后缀因果遮罩；metadata 通常整次前向只 plan 一次；forward 内写 KV | 检查层前后使用独立阶段 metadata，按原位置生成遮罩和写位置 |
| [qwen3.py](../../python/minisgl/models/qwen3.py)、[utils.py](../../python/minisgl/models/utils.py) | residual 位于 Attention 外层 | 行选择必须同时作用于 hidden、residual、位置和输出映射 |
| [embedding.py](../../python/minisgl/layers/embedding.py) | LM Head 通过 `get_last_indices()` 选择每请求最后一行 | 稀疏布局必须返回原 Prompt 最后 token 的实际行号 |
| [cache.py](../../python/minisgl/scheduler/cache.py)、[service.py](../../python/minisgl/disagg/service.py) | 成功请求可发布准确 Radix；D 可重绑到已有页 | 增加每请求缓存策略，融合请求跳过新增页发布与 D 重绑 |
| [dram_service.py](../../python/minisgl/disagg/dram_service.py) | D 可异步保存包含新增 token 的完整页 | 融合请求整个 Decode 生命周期禁止向准确历史池 offload |
| [shared_handoff_directory.py](../../python/minisgl/disagg/shared_handoff_directory.py) | 完整页按前缀哈希缓存，只有尾页临时；完成时只 drop 尾页 | 扩展请求专用整页及完整回收路径 |
| [pool_handoff_protocol.py](../../python/minisgl/disagg/pool_handoff_protocol.py) | v1 字段、版本和五段 timing 白名单严格 | 新描述符与诊断结构单独版本化，保留 v1 |

LMCache 的本地参考版本为 `dev / 952ac99251237e158f4ca1573df64a15cfac8989`，
其中 MP 仓库负责匹配、预取、re-RoPE 和 scatter，模型侧执行属于外置插件。
公开 in-process 参考实现中的 K 偏差 top-k 是首版算法依据，不能把该旧执行器直接搬入本项目。

## 3 准确性与缓存隔离

### 3.1 KV 类型

| 类型 | 语义 | 首版持久化规则 |
|---|---|---|
| `EXACT` | 当前模型和前文下准确执行产生的 KV | 沿用现有准确缓存与历史池 |
| 素材 KV | `EXACT` 页被用于不同前文或位置 | 素材自身仍只读；在目标请求中按近似输入处理 |
| `REQUEST_ONLY` | 实际执行融合后得到的请求状态 | 只服务当前请求，不登记为准确前缀或后续素材 |

一旦读取了近似素材，后续新计算 token 及 Decode KV 都可能继承误差，不能因为“本轮计算过”
就标为 `EXACT`。首版对整个实际融合请求的新增页执行 `REQUEST_ONLY` 策略。
已锁定的原准确前缀仍保持原身份和引用，不覆写它，也不因结束一个融合请求而撤销其他引用。

`r=1` 是全选重算的验证端点；首版仍保守使用新执行路径的请求级隔离，暂不自动把其结果认证为可持久化素材。
没有执行融合、在前向前回退至现有准确路径的请求，才沿用原发布规则。

### 3.2 不变量

1. 非前缀命中数不增加 `Req.cached_len`，不伪装成连续已完成前缀。
2. 素材页和受保护的准确 GPU 页只读；re-RoPE 与新 KV 写入均落在请求私有 GPU 页。
3. 每层 Attention 读取的逻辑 KV 范围必须完整有效；未命中位置不能保留未初始化数据。
4. 未命中 token 和最后 Prompt token 必算；比例预算不能排除它们。
5. D 安装 P 最终使用的融合 KV，不根据相同 token IDs 换成另一份 Radix 状态。
6. 近似 Prompt、接缝页和 Decode 新页均不进入准确 Radix、准确历史池或素材索引。
7. `old_position == new_position` 只表示无需位置旋转，不能证明前文一致。
8. 源素材读引用与最终交接引用分别持有、分别排空，超时不构成 DMA 完成证明。

未来若允许持久化近似 KV，身份必须包含素材来源及算法版本；仅增加一个 ratio 或 namespace
不足以保证相同输入得到同一份 KV。当前共享目录只允许绑定一个模型域，也不能直接换用另一个
`PrefixHashSpec.cache_namespace` 而继续沿用现有目录和描述符校验。

## 4 模块与接口分工

P0 已交付前三个 Python 模块、参考测试及独立探针。P1 新增离线 executor/attention/runtime 和
单卡微基准，不修改现有运行时；P2 增加默认关闭的内容索引、目录 mixin 和源读释放控制器。
P3/P4 已按用户后续单独授权接入在线模块，实际交付边界见第 13 节与各阶段说明。
P1 当前支持范围以单独说明为准，工程授权不等于 P1 质量已达标。

| 拟新增位置 | 职责与边界 |
|---|---|
| `python/minisgl/recompute/config.py` | 参数、模型和工作区约束；开关关闭时不建立额外执行资源 |
| `python/minisgl/recompute/types.py` | `RequestCachePolicy`、`RecomputePlan`、`LayerState`、阶段 metadata |
| `python/minisgl/recompute/reference.py` | P0 小规模确定性 CPU 参考；严格原位置遮罩、Layer 1 全量 KV 写入、必算集合及稳定位置破平 |
| `tools/pd/probe_flashinfer_recompute_mask.py` | P0 独立远端 GPU 探针，不加载模型，不接服务 |
| `docs/pd/flashinfer_recompute_probe.md` | 探针命令、数值与耗时判定及报告解释 |
| `python/minisgl/recompute/executor.py` | 调用现有 Qwen3 权重和算子，控制早期层、检查层、后续层；不拥有模型副本 |
| `python/minisgl/recompute/attention.py` | 非连续 Query 的 FlashInfer 适配、遮罩与规划缓存 |
| `python/minisgl/recompute/runtime.py` | P1 离线单模型、私有 KV 池、本地权重和有屏障的素材恢复 |
| `python/minisgl/disagg/fragment_index.py` | 有界内容索引、逐 token 确认、候选排序和失效；查询结果仅为 Hint |
| `python/minisgl/disagg/fragment_protocol.py` | 片段元数据和目录 RPC 的版本化契约 |
| `python/minisgl/disagg/fragment_copy.py` | P2 已提供源 H2D 完成后的异步释放控制器；GPU 范围读取、re-RoPE 和 scatter 尚待后续阶段 |
| `python/minisgl/disagg/shared_fragment_directory.py` | P2 opt-in 目录 mixin；准确素材登记、原子 claim、源计费及失效 |
| `python/minisgl/disagg/recompute_service.py` | 请求状态机、额度、目录 future、取消与诊断，接入 WorkerService |

既有文件的修改分工：

| 文件或模块 | 修改内容 |
|---|---|
| `core.py`、`scheduler/utils.py` | 可选请求计划及 batch 行映射；不改 `cached_len` 的含义 |
| `scheduler/prefill.py`、`scheduler/scheduler.py` | whole-prompt 组批、已预分配页的 prepare、Prompt token_pool 填充、准确回退及稀疏位置元数据 |
| `scheduler/cache.py` | 明确已分配范围与缓存长度的边界；如提取新准备接口，普通 `allocate_paged()` 的语义保持不变 |
| `engine/config.py`、`engine/engine.py` | 额外工作区预算和初始化；保持一次模型调用只采样、推进长度、记录完成一次 |
| `models/qwen3.py`、`models/utils.py`、`layers/attention.py` | 模型按计划选择执行器，保留现有权重、Norm/MLP 语义，传递 residual 和选中行 |
| `attention/fi.py`、`layers/embedding.py` | 阶段 metadata、准确遮罩、KV 写入及 LM Head 最后行契约 |
| `disagg/shared_dram_directory.py`、`shared_handoff_directory.py` | 素材登记/失效、原子 claim、联合计费和临时整页全生命周期 |
| `disagg/pool_handoff_protocol.py`、`pool_handoff_service.py`、`pool_handoff_client.py` | v2 描述符及能力协商，P/D 请求级缓存策略，代理责任转移 |
| `disagg/service.py`、`dram_service.py`、`routed_client.py` | 调度与取消、全部发布入口隔离、路由兼容能力检查 |
| `disagg/cluster_config.py`、`launcher.py`、`worker.py` 及参数解析入口 | 配置透传、启动检查、Worker 能力与实际资源计划 |
| `tools/pd/bench_ab/` | 新诊断字段的兼容采集，保持既有 E0/E1/E2 的定义和失败门禁 |
| `tools/pd/bench_recompute/` | P1 raw-token 单卡质量/TTFT；P5 新增独立系统 SSE、源覆盖校验、开闭环测量与报告，保留原 A/B 入口 |

核心内部对象采用不可变计划与请求级执行状态，避免跨请求共享可变 token 索引。

| 对象 | 必要字段 |
|---|---|
| `FragmentRecord` | 内容 digest、token IDs、模型及 RoPE 域、来源身份、原位置、页列表和 generation、来源为 EXACT |
| `FragmentMatch` | 素材身份、源 token offset、目标 `[start,end)`、覆盖长度；本身不持有租约 |
| `RecomputePlan` | request_id、准确前缀长度、匹配范围、miss、必算位置、检查层、比例、版本、容量估计 |
| `RecomputeGrant` | 独立 `grant_id`、固定素材 reader owner、素材读租约、目标页计划、handoff token、计费页数 |
| `LayerState` | hidden、residual、原 Query 位置、GPU `out_loc`、每请求行边界、最终采样行、执行阶段 |

拟定的公共契约：

```text
FragmentCatalog.lookup_candidates(tokens, domain, limits) -> matches       # 无租约
SharedDramDirectory.begin_recompute_handoff(request, matches, output_plan)
    -> busy | RecomputeGrant                                             # 全有或全无
SharedDramDirectory.finish_fragment_reads(grant_id, drained=True) -> ack   # 必须有本地完成凭证
SelectiveRecomputeExecutor.forward_layers(model, batch, plans) -> LayerState
```

保留 `model.forward() -> logits` 的外层契约。Qwen3Model 选择普通或重算执行器，后者返回全部
DecoderLayer 完成后的 hidden/residual 和行映射，尚未执行 final norm。两条路径在 Qwen3Model
汇合后复用现有 `self.norm`，Qwen3ForCausalLM 继续调用现有 LM Head。Engine 统一采样、执行
`Req.complete_one()` 并记录完成事件；Scheduler 继续负责 token_pool 写回。
一次完整 Prefill 只推进一次请求长度，执行器不能按层自行采样或修改请求长度。

`grant_id` 与 handoff token 分开。素材 reader owner 固定为 P 的目录身份，adopt 只转交输出页
责任；`finish_fragment_reads` 校验 owner，使用现有 RPC seq/回执机制重放，重复释放幂等。

## 5 内容索引与素材登记

保留现有 SHA-256 前缀哈希链。新内容索引把与前文无关的片段 digest 映射到一组有界素材版本，
最终仍通过页定位信息和 generation 读取具体 KV，不改变旧前缀 key 的含义。

首版只登记完整、源位置按 16-token 页对齐、长度为 256 tokens 的片段，不索引临时尾页。
首版目标匹配起点必须按 16-token 页对齐。较短片段、不完整来源范围及非页对齐目标候选按 miss
计算，不把它们自动放宽到近似匹配。源登记步长为 256，即从原 Prompt 位置 0 起的非重叠完整块；
查询仅探测目标位置 0、16、32……，查询步长为 16 tokens。
不登记每隔 16 tokens 的全部重叠窗口，因此首版覆盖率会受原存储块边界影响。

登记顺序为：准确执行 → 对应完整页 D2H → Event 完成 → READY 提交 → 登记素材。
目录确认所有组成页仍为相同 generation、READY、非临时页，并绑定来源身份；不能仅凭文本指纹
声称 KV 已可读。GPU-only Radix 页在进入共享历史池前不作为首版素材。

查询先滚动窗口筛候选，再逐 token 比较确认。相同文本的多个来源按固定次序选择，例如先比较
NUMA 恢复成本，再按稳定来源 ID 决胜；选择结果写入诊断，不能假定不同来源在质量上等价。
重叠目标范围使用确定规则去重，同一来源可出现在目标多个非重叠且页对齐的位置。
偏移 1/15/17 等任意 token 目标匹配仅属于 P6；这不限制检查层选中的单 token Query 位置。

每内容的来源数、全局记录数、每请求候选数和查询时间均有上限。源页淘汰或 generation 改变时
失效片段；查询和最终 claim 再复核。索引更新使用页状态事件和反向索引，避免恢复全表 health
扫描。事件丢失或目录重启时清空相应 Hint，不能保留无法验证的旧所有权。
重建内容索引不等于允许在旧 SHM 仍有 DMA 所有者时无状态重启目录；仍遵守停止相关 Worker、
排空或确认进程死亡后再重建共享池和目录的原有边界。

## 6 准入和内存预算

先估算完整 GPU Prompt 页、未来输出预算和工作区，再由目录在一个锁内验证所有来源并取得
源页引用和目标页额度。任一来源失效、页不足或水位不足，回滚所有新引用与 grant。
GPU 实际分配失败时，服务线程释放目录计划后再等待或回退，不能持有部分 grant 无限等待。
这不要求跨 GPU 分配器和共享目录建立分布式事务。

目录先保护全部素材源页及最终输出中复用的准确共享前缀页，再执行淘汰和其余目标分配。
P 的 HBM handle 锁不能替代准确 DRAM 页的保护；分配自身也不能淘汰仍待使用的素材或输出前缀。

源片段不能使用现有 `pin_prefix()` 的“部分连续命中即返回”契约来代替全片段 claim。
多片段 claim 必须全有或全无；同一请求重复使用的物理源页只取得一次独立素材读引用。

保留 `handoff_reserved_pages` 的原含义，新增 `fragment_source_reserved_pages`。
首版保守采用：

```text
handoff_reserved_pages + fragment_source_reserved_pages <= handoff_pin_limit
```

handoff 按整个 Prompt 页数含尾槽计费，素材按本请求独立保护的唯一源页数计费；跨请求共享可以
重复计费，以保持简单上界。P 的全部素材 H2D 读取完成事件就绪后，第一时间异步提交源租约及
计费释放，不等待 early/check/partial forward 结束；交接计费仍到 D 安装完成才释放。
释放 RPC 的提交不等于目录已完成回收，客户端只在成功回执后确认计费归还；超时/丢回执按 owner/seq
幂等重放，不得乐观扣减。
单请求超过水位容量时明确报错或在占用资源前回退，不进行无界 busy 重试。

GPU KV 仍按完整上下文准入，不能按 `r*N` 预留。已有 Qwen3-8B 布局中，8K 全层 KV 约
1.125 GiB；重算 15% token 不会消除其余 KV 的存储和读取需求。
复用现有有界拷贝 staging；新增工作区包含检查层旧 K 读取、评分、top-k、行索引、mask 和
后端规划空间，并由 Engine 在自动规划 KV 页数前扣除。使用 Torch 临时张量的峰值也计入上界。

保持服务器现有 CPU、NUMA3/4 内存绑定、first-touch、注册及 memlock 校验；不新增 Host→Host
payload 中转。NUMA 恢复成本来自实际素材位置，远端系数只是估计，需要真实带宽和负载校准。

## 7 请求执行流程

```mermaid
sequenceDiagram
    participant Proxy as 代理
    participant P as P 服务与执行器
    participant Dir as 共享目录与内容索引
    participant D as D 服务
    Proxy->>P: 新协议请求及策略
    P->>P: 准确前缀匹配与容量估算
    P->>Dir: 内容 Hint 查询
    P->>P: 验证覆盖并比较预计成本
    P->>Dir: 原子素材 claim 与完整输出额度
    P->>P: 私有 GPU 页分配
    P->>P: H2D 素材与 K re-RoPE
    P->>Dir: P 素材读取完成后释放源租约
    P->>P: 早期全量层与检查层评分
    P->>P: 必算 token 加选中 token 的后续层
    P->>P: 最后 Prompt 行采样首 token
    P->>Dir: 最终融合 KV D2H 完成后 commit_and_pin
    P-->>Proxy: 请求专用描述符
    Proxy->>Dir: adopt
    Note over Proxy: 返回首 token
    Proxy->>D: 有界准入重试，REQUEST_ONLY
    D->>Dir: 独立 reader claim
    D->>D: 安装最终 KV，完成 Barrier 2
    D->>Dir: 释放交接引用与全部请求专用页
    D-->>Proxy: installed 与后续 token
```

### 7.1 规划与恢复

沿用实际匹配和锁定的准确前缀 `h`。剔除被它覆盖的素材，再做目标重叠消解；没有足够命中
或预计无净收益时，在模型前向前转为准确请求。原准确前缀 HBM 页不写入融合结果。

素材恢复到 `[h,N)` 范围的私有 GPU 页。先完成 H2D、目标 K 的 re-RoPE 和相应 Event，
再运行首版执行器。即使同一素材复用多次，各目标位置也使用独立可写槽位。
只修正模型声明的 K 旋转维度；V 不旋转。检查 RoPE 范围、dtype、head 布局和位置上界。

新增 `_prepare_recompute_batch` 分支：记录 `ctx.req`、实际 `ctx.allocated` 和既有页表映射，
将准确前缀之后的 Prompt token IDs 显式填入 GPU token_pool，构建输入/输出映射和阶段 metadata。
这个分支不再调用 `CacheManager.allocate_paged()`，也不由 PrefillAdder 再次估算、分配同一组页。
当前 allocator 根据 `cached_len` 分配，若预装素材后沿用它，会重新分配并覆盖原页表，造成素材丢失
和页泄漏；不能通过抬高 `cached_len` 规避。页的已分配范围与连续准确前缀长度分别维护。
绕过 PrefillAdder 时仍必须补齐它原先负责的 token_pool 输入填充，避免前向读取旧 token IDs。

现有 `PoolCopyTask` 适合整页及单尾页最终交接，没有 source offset；partial 分支也不能直接
处理多个裁剪片段。素材拷贝使用显式 `(source_offset, target_start, valid_tokens)` 的范围计划，
每项有独立索引范围。首版仅处理页对齐目标范围，优先连续页批量 DMA；不对齐目标页的 scatter
和多个裁剪片段移至 P6，后续扩展不能复用单尾页假设。

为全部素材 Host 读取记录独立的完成事件。事件就绪后，服务线程立即将源租约和计费释放交给
异步元数据执行器，再推进 forward；不等待计算结束，也不在 GPU 热路径阻塞等待释放回执。
re-RoPE 只读取私有 GPU 副本时，不延长 Host 源页引用。若后续改为逐层恢复，必须等最后一次
源读取完成。目录回执前仍保守持有所有权状态，计费和回收以目录确认结果为准。
位置变换只修改 GPU 私有副本，原共享 payload 和控制头保持不变。

### 7.2 早期层与 token 选择

首版检查层为零基 Layer 1。Layer 0 对全部待处理位置 `U=[h,N)` 执行完整前向，并将全量新 K/V
写入请求私有 GPU 页；准确前缀 `[0,h)` 继续只读复用。Layer 1 也先对 `U` 全量生成新 Q/K/V，
完成 Q/K Norm 和目标位置 RoPE，再在旧 K 尚未被覆盖时对集合 `R` 评分：

```text
score[i] = sum((float32(K_new[i]) - float32(K_loaded[i])) ** 2)
U = [h,N)                            # 本轮待处理范围，准确前缀不在其中
C = 素材实际覆盖位置 ∩ U
M = (U - C) ∪ {N-1}                  # miss/hole 及最后 Prompt token
R = C - M                           # 仅对可选素材 token 分配比例预算
k = min(|R|, max(1, floor(r * |R|)))，R 为空时 k=0
S = 按原位置排序的 M ∪ TopK(score[R], k)
```

比例分母为 `R`，不是整个 Prompt。每请求独立 top-k，分数并列按原位置确定顺序，后续层沿用 `S`。
评分只用 K 是启发式；新 K 与 V 更新相同的 token 集合，不代表 V 偏差一定被 K 完整捕获。

`K_loaded` 必须在 `store_kv()` 覆盖前读取；可以直接在私有页上评分，或保存检查层必要的旧 K，
不能为每层保存全量 KV 备份。先核实新旧 K 已处于相同 Norm、位置和数值阶段。
评分及 `S` 选取完成后，Layer 1 将 `U` 的全量新 K/V 写入私有页，而不是只写 `S`。
因此 Layer 0 和 Layer 1 的 KV 都是当前请求的全量新状态；Layer 1 仅在 Attention/O projection/MLP
及 residual 行处理中裁剪为 `S`，更深层才只计算并写入 `S` 的新 K/V。

检查层完成全量 KV 写入后，行选择作用于 Q、hidden/residual、原 Query positions、Query out_loc
和每请求行边界；后续层才将 K/V 待写行也缩到 `S`。需要在 DecoderLayer 与 Attention 间传递
`LayerState`，而不只改变 Attention 的返回长度。
检查层直接复用已经生成的新 Q/K/V：全量写入本层 KV 后，以 `Q[S]` 和完整 KV 完成本层
Attention、O projection 和 MLP，不重复做本层 QKV 投影。之后的层才从紧凑 hidden 重新生成 Q/K/V。

### 7.3 后续层与采样

Layer 2 及更深层先计算 `S` 的 Q/K/V，将同一组位置的新 K/V 写入私有页，然后以 `Q[S]` 读取
完整逻辑 KV `[0,N)`。这些深层由准确前缀、未选中素材和本层新写 KV 共同覆盖；Layer 0/1
则遵守第 7.2 节的全量新 KV 写入规则，不因 Query 已裁剪而退回旧素材 KV。

原 Query 位置为 `p` 时，仅允许读取本请求的 `j <= p`。例如 Query 原位置 `[20,100,500]`
必须分别止于 20、100、500；不能把 Q 压成三行后继续套连续后缀的默认因果对齐。
首版使用准确自定义遮罩，不使用按粗块近似的因果遮罩。

当前 FI 将物理 16-token 页展平为逻辑 `page_size=1`，metadata.indices 表示 token slot。
首版继续使用该视图；不能把 wrapper 的 page_size 改成 16，却继续传 token slot 索引。
若以后改为真实物理页视图，需另行转换块索引、页内 offset 和尾页有效长度。

现有 `FIMetadata.initialized` 不能跨越行数和 mask 的变化直接复用。为早期层与 PARTIAL
阶段分别规划 metadata，保留现有 pinned planner staging 的 `last_event` 保护。
后端对 packed mask、FA2/GQA 和实际 dtype 的支持以服务器安装版本的 GPU 测试为门禁。
避免逐层 GPU→CPU 获取 top-k 索引；Query 数量和行边界由请求计划推导，索引与 mask 尽量留在 GPU。

内容匹配的 16-token 对齐不要求 `S` 中的 Query 自身页对齐；评分仍按 token 选择，遮罩始终使用
这些 token 的原位置。最终保证 `N-1` 在 `S` 内，LM Head 的最后行索引指向它在紧凑布局中的位置。
完成最后层后才统一采样、推进请求长度和写回 token_pool；不把每层执行当成一次完整 forward。

### 7.4 组批与长请求

GPU 原型可以单请求独立 batch，但只能用于功能验证。原型请求必须由专用 whole-prompt
调度分支完整容纳，不能先进入现有 PrefillAdder 再发现自己被切块。
Prompt 超过支持预算时，在执行前回退到原准确 Chunked Prefill。

正式性能阶段支持多个完整可容纳的融合请求组批，保持逐请求行边界和 top-k；普通请求与融合请求
首版分 batch，使用公平选择避免一类长期饥饿。已持有 grant 的请求不能在两个调度器中重复入队。
请求数、完整 token 数、GPU 页和工作区都是组批上限。

真正的融合 Chunked Prefill 后续单独实现：明确全局/块内位置、跨块素材引用、各层有效 KV、
后续块对近似前文的依赖以及只在最后块采样。未交付前不对长请求宣称支持融合。

### 7.5 阶段上下文隔离

当前 AttentionLayer 通过 `get_global_ctx().batch` 取得 positions、out_loc 和 metadata。
P1 必须使用独立阶段上下文视图：为 early/check/partial 构造新的只读 Batch 视图和资源引用，
由 executor 的 context manager 临时绑定该视图，并在 `try/finally` 中恢复原上下文。
禁止原地改写原始全局 Batch 的 positions、out_loc、attn_metadata、input_ids 或请求列表，
也不能通过修改原 Req 的 cached_len 来表达阶段进度。阶段视图保持 `phase="prefill"`。

取消或任意一层抛异常后，原 Batch 和 Context 绑定必须完整恢复；GPU 已提交工作仍按原所有权排空，
不能用恢复 Python 视图替代 DMA 屏障。P0 CPU 参考以显式参数和局部状态执行，不导入、替换或
修改当前全局 Context；在线上下文适配属于 P1，须增加正常/异常/取消恢复测试。

## 8 共享池与协议扩展

本节保留 P2/P3 的目标契约。用户已分别明确授权默认关闭的 P2 和 P3 工程实现，三个目录/协议
文件的开发冻结按该授权解除；P1 的有标签质量状态不因工程推进自动变为通过。

### 8.1 请求专用完整页

新增页用途 `EXACT_HISTORY` 与 `REQUEST_TEMP`，保留现有 FREE/STAGED/READY/QUARANTINED
状态和 generation。用途是目录元数据，不改变 SHM payload 布局和控制头几何。

请求专用整页使用带域标签、transfer_id 和逻辑页序号的内部身份，不用准确前缀哈希去重，
不进入 `entries`、lookup 快照、LRU/LFU 或素材索引。Handoff record 必须显式记录所有请求专用页。
当前 `_finish_handoff()` 只 drop 尾页，需要扩展成功、abort、取消、断连、进程死亡及关闭路径；
不能仅把分配标记改成 `temporary=True`。这类页不在 `entries`，必须始终能由所有权记录找到。

每个目标完整页：若确认为未变的准确前缀且已有对应共享页，可沿用原槽位；其余页将最终 GPU KV
D2H 到请求专用 grant。原始非前缀素材不能直接放进最终描述符，即使它没有被 top-k 选中。
尾页继续只传有效 token，不进入哈希索引。D 安装后立即回收请求专用整页和尾页。

### 8.2 新请求和描述符

保留 `StartRequest` 和现有 v1 消息。新增操作建议为 `prefill_to_shared_pool_recompute_v1`，
顶层包含原 `request` 和受校验的策略；实际是否融合由 P 的计划决定。
新增 HandoffDescriptor v2，保留完整 Prompt 覆盖、页唯一性、模型域和池身份校验，并增加：

| 字段 | 契约 |
|---|---|
| `cache_policy` | 实际执行结果的 `EXACT` 或 `REQUEST_ONLY`，不能由终端用户任意声明准确 |
| `page_kinds` | 与完整页逐项对应，标识准确历史页或请求专用页 |
| `recompute_policy_version` | 评分、选择与遮罩语义版本，用于记录与兼容校验 |
| `diagnostics` | 另带 schema version 的可选细分数据，不扩展原 timing 白名单 |

重算 grant 自创建起固定为 `REQUEST_ONLY`。目录 handoff record 同时保存策略及各页用途，
D reader claim 必须将描述符与该记录逐项核对；代理不能通过改写字段把临时页声明为准确历史页。
准确回退须撤销旧重算 grant，再沿准确协议取得新计划，不就地把旧 grant 改标为 EXACT。

v1 的解析和拒绝未知字段规则保持不变，新解析入口按版本分派。
P、代理、D 及目录同时公布并协商描述符/片段 RPC 版本、页用途和请求级缓存策略能力。
未知版本在分配和 DMA 前拒绝；启用功能但所需组件不兼容时明确报错，不静默声称已融合。
控制消息仍遵守现有 8 MiB 上限，并另设片段数量上限，避免用 token 级大字典作 wire metadata。

### 8.3 P 和 D 的缓存策略接入

| 接入点 | `REQUEST_ONLY` 的处理 |
|---|---|
| `WorkerService._free_pages()` | 跳过 `cache_req(finished=True)`，等待 reader 后用私有页清理路径释放；解锁原准确 handle |
| `PoolHandoffServiceMixin._pool_start()` 的 D 分支 | 调用 `_reserve_pages(ctx, reuse_prefix=False)`，仍预留完整上下文和未来输出预算 |
| `_pool_progress_context()` 安装完成分支 | 跳过 `cache_req(..., rebind=True)`，不得采用同 token IDs 的其他状态 |
| `DramServiceMixin._stage_dram_live()` | 从 Prompt 到整个 Decode 都跳过准确历史 offload |
| prefix/tier publisher 和素材登记 | 拒绝发布该请求新增页；不能只过滤最终结束点 |

上述决定按请求生效，不全局关闭 D Radix。D 的实际导入 token 数、HBM 压力和 H2D 可能因此增加，
必须在性能报告中列出。将来允许复用 D 上已证实一致的准确前缀，需要另加状态身份验证。

## 9 所有权与状态机

拟新增阶段按服务线程推进，不在控制线程修改页表或调度器：

```text
planning -> claiming -> gpu_reserving -> loading -> input_fence
         -> early_forward -> check -> partial_forward -> sampled
         -> pool_writing -> pool_committing -> pool_wait_adopt -> retired
```

前向中的 early/check/partial 属于一次完整模型执行，不向 PrefillManager 重复提交同一请求。
目录 future、复制任务和取消状态挂在该请求上，继续由现有单 GPU service owner 管理。
这些阶段不改变 `Batch.phase`，该字段仍为 `prefill`；否则现有 Attention 分派和 LM Head
最后行选择会进入错误分支。控制消息推进仍可记录取消，但不能释放正在被本次 forward 使用的页。

| 资源 | 首个所有者 | 安全释放点 |
|---|---|---|
| 准确前缀 HBM handle | P 请求 | 不再用于当前计算且请求页可释放，保持其他缓存引用 |
| 素材共享页读租约 | P 的 RecomputeGrant | 全部相关 H2D reader 完成并复核 generation 后立即异步释放，不等待前向结束；目录回执确认计费归还 |
| GPU 私有页及行选择工作区 | P 请求或有界 worker workspace | forward、素材复制和最终 D2H 都不再使用它们 |
| STAGED 请求专用交接页 | P handoff record | D2H 已排空后 abort，或正常 commit 后转交引用 |
| 已提交交接 pin | P，随后代理 adopt | D Barrier 2 后，或无 D reader 且请求清理完成 |
| D 独立 reader | D 请求 | H2D 和 token table 安装完成 |
| D 私有 GPU 页 | D 请求 | Decode 停止且所有 reader 完成，结束时不发布新增近似缓存 |

Barrier 1 后原子 commit+pin，再由代理 adopt 并返回首 token；D 准入仍在首 token 后有界重试。
Barrier 2 后释放 D reader、交接 pin 和所有请求专用共享页，不能等到整个 Decode 结束才回收。
源素材引用的提前释放不代表交接 pin 可以提前释放。

取消先停止未提交工作，再排空已提交的 H2D、re-RoPE、计算和 D2H。失败及部分提交也记录完成事件，
保留任务创建时捕获 producer event 的修复，不重新等待下一次长 Prefill。
未知 CUDA completion 仍要求隔离资源并退休 Worker。socket 断开不证明 DMA 排空；已确认进程死亡
才能使用目录的进程退出回收边界。

首 token 前回退到准确计算必须先排空并归还旧计划，重建干净私有状态，保留同请求的输出和去重语义，
不能在已有部分融合 KV 上继续“准确后缀”并宣称完整重算。首 token 后禁止透明重放。

## 10 参数与兼容性提案

以下保留原始参数提案；部分已在 P3/P4 实现，部分仍是后续设计。当前 CLI 以实际解析器和
P3/P4 说明为准，不能把下表全部当成已有选项。实际值应写入 run.json、health 和每请求诊断。

| 拟新增参数 | 初始值或规则 | 作用 |
|---|---|---|
| `--pd-enable-selective-recompute` | 关闭 | 显式启用实验路径 |
| `--pd-recompute-check-layer` | `1`，零基，限制在支持范围内 | 早期计算与评分边界 |
| `--pd-recompute-ratio` | `0.15`，`0 < r <= 1` | 可选素材 token 的重算比例；质量实验点，不是质量保证 |
| `--pd-fragment-tokens` | `256`，为物理页大小整数倍 | 完整素材匹配单元 |
| `--pd-fragment-min-hit-tokens` | `256` | 小命中回退门槛，仍受成本判断约束 |
| `--pd-recompute-workspace-mib` | 实现前由 geometry 规划器给出上界，启动记录实际预算 | 有界共享工作区，超出支持范围则准确回退或拒绝配置 |
| `--pd-fragment-match-budget-ms` | 实现时经 CPU 基准确定有界默认值 | 超预算放弃片段计划，记录回退 |

P0 只固定独立 CPU 参考配置的默认值，不把上述 CLI 接入生产参数解析器。GPU 工作区预算在 P1
按原型峰值和 geometry 实测校准，内容索引查询预算在通过硬门禁后的 P2 校准；不能靠任意常量承诺
8K/并发容量，也不能为取得这些默认值提前建设目录。
首版不提供直接纯复用的 `r=0` 生产选项；可在 CPU 研究对照中单独测量其质量。
未支持的模型、传输后端或 Attention 能力在启用时明确报错。运行时无命中、长度不支持、
目录页失效、预算不符或成本不划算，则在前向前准确回退并记录原因。

原 `pd-handoff-*`、copy executor、前端流线程池、哈希进程数和 NUMA 参数保留。
不扩大 CPU 计算进程池来替代流水线设计，也不实现隐式跨 Worker 请求重放。

## 11 观测与收益判断

保留 `t_p_prefill`、`t_p_d2h_commit`、`t_proxy_d_queue`、`t_d_h2d_install`、`t_d_step2`
的原定义与 v1 白名单。新增 diagnostics 使用独立版本，同时更新 token_server、workload_client
和 summarize；缺失或未执行阶段为空，不能补零。

新增观测至少包含：前端哈希/等待、P 控制队列等待、内容匹配、源与目标额度等待、GPU 行/页等待、
准确前缀恢复、素材 H2D、re-RoPE、早期层、评分/top-k、后续层和最终 D2H。
CPU 等待用所在进程 monotonic duration；GPU 阶段用同流 Event，不能跨进程直接相减。
异步阶段可能重叠，分别报告 span，不强行相加为 E2E；batch 计算时间不得重复当成各请求独占 GPU 时间。

计数包括准确前缀 tokens、素材覆盖 tokens、可选集合大小、必算和实际重算 tokens、各方向实际字节、
临时整页峰值、源 pin 峰值、D 实际导入 tokens、回退原因以及源素材身份。
单独记录 `fragment_source_busy_count` 与 `fragment_source_wait_s`：输出额度本身可满足、加入
`fragment_source_reserved_pages` 后超过水位的 busy 归因于 source 水位；不能合并进普通目标额度 busy。
等待时长按该原因实际占用的等待区间累计，重试次数与时间分别报告，不重复累加 RPC 与同一等待区间。
另外记录源读取完成到异步释放提交、以及提交到目录回执的延迟，暴露释放被计算或元数据队列拖延的情况。
分母明确为符合查找条件的请求或 token，素材覆盖率不冒充最终计算节省率。

D 每个 Decode batch 记录实际行数和持续时间，并按 request_id 与客户端背景/突发分类关联，
报告时间加权并发和非 Decode 前向时间比例；后者包含传输和控制工作，不能当成物理 GPU 空闲率。
周期 health 作为补充，不能用客户端 12 lanes 或峰值 batch 代替实际负载。
同时记录 D 排队与共享池 pin 水位：D 对本请求的准入在首 token 之后，但积压占用的 pin 可能间接
阻塞后来请求的 P 额度，不能忽略该反馈。

```text
净 TTFT 收益 = 计算及排队减少
             - 新增匹配、恢复、re-RoPE、评分、遮罩及最终交接差额
```

先全量恢复再计算的首版不承诺隐藏 H2D。完成正确性与组批后，再评估逐层恢复和计算重叠。

## 12 验收矩阵

| 类别 | 必测契约 |
|---|---|
| 索引与布局 | 重排、插入、相同位置不同前文、重复素材、重叠候选；首版目标偏移 0/16/32，拒绝或回退 1/15/17；尾段、不同域、generation 失效；任意 token 偏移的成功复用测试属 P6 |
| 选择与计算 | 每请求独立 top-k、稳定位置破平、miss 永远必算、最后 Prompt token 永远存在、空命中、全部命中、全选重算；Layer 0/1 全量新 KV 写入，Layer 1 仅 Attention/MLP 裁剪 |
| Attention | 原位置精确因果遮罩，无未来信息泄漏和跨请求读取；GQA、Q/K Norm、RoPE；独立阶段视图及正常/异常/取消后全局 Batch 恢复；P0 远端 fa2 packed mask 探针 |
| 采样与调度 | 最后行映射、完整前向只推进一次、单输出 token、EOS/ignore_eos、组批剩余 budget 不切碎融合请求、公平性；预装后页表不变、无双分配/页泄漏、Prompt token_pool 正确 |
| 缓存隔离 | 素材逐字节不变；准确 HBM handle 不被覆写；融合后再运行准确请求不被污染；D 不重绑、不保存派生 KV |
| 目录与水位 | 原子 claim 失败无部分 pin；源/目标联合计费；source 水位 busy 次数和等待时长独立归因；H2D 完成即异步释放源计费；多个请求争用；各状态临时整页正确回收 |
| DMA 与故障 | 延迟/失败 Event、部分提交、取消、lost adoption ack、D busy、代理退出但 D reader 在途、进程死亡、重复释放 |
| 兼容与回退 | 功能关闭的原路径、新旧 schema 协商、未知能力拒绝、拒绝将 REQUEST_ONLY 伪报为 EXACT 或伪报页用途、完整排空后准确重算、首 token 后不重放 |

测试落在现有回归发现范围内：`tests/core/test_recompute_reference.py` 验证数值、位置与选择；
`tests/disagg/test_fragment_index.py`、`test_recompute_directory.py` 验证索引、额度和回收；
`tests/integration/test_pd_selective_recompute.py` 验证真实服务与隔离；
`tests/integration/test_pd_selective_recompute_gpu.py` 以显式 GPU 条件运行模型与后端用例。
本轮只交付 `tests/core/test_recompute_reference.py`；目录、服务和模型 GPU 集成文件在对应门禁后新增，
不复制现有测试已覆盖的同一契约。新实验 driver 的协议、失败分母及质量状态
测试放在 `tools/pd/bench_recompute/tests/`，实现后将该目录显式加入回归入口。

CPU 参考执行器使用小模型和真实 tensor Attention，不照抄待测实现作为“参考答案”。全选重算先比
各层 KV/logits 的数值容差及 greedy 输出；不同 kernel/shape 的 BF16 不承诺位级一致。
CPU Event/mock 测试不代表真实 CUDA、双 GPU 注册、NUMA 带宽或性能通过。

功能关闭的原 E0 严格 token-ID 门禁继续有效。`r<1` 的质量实验单独报告分歧，不能把原 E0 的
失败改写成 PASS。使用固定输入、确定性采样、任务正确率，以及固定后续 token 的 teacher-forcing
logits 对比，区分单步偏差与自回归分歧传播；质量允许下降的阈值需在性能实验前确定。

开发环境中的 CPU 回归命令，实际执行结果逐轮记录，不引用历史 passed 数充当本轮结果：

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
  .venv/bin/python -B -m pytest \
  tests/disagg tests/integration tests/core tests/misc tools/pd/bench_ab/tests \
  -q -o addopts='' -p no:cacheprovider
```

## 13 分阶段交付与硬门禁

推进顺序固定为串行，不再并行开发 P1 与 P2：

```text
P0 修订方案、独立 CPU 参考与 GPU 探针
  → 用户在远端 4090 运行探针并确认
P1 单卡 Qwen3-8B GPU 原型 + 4090 单卡质量与 TTFT 净收益微基准
  → 远端实测质量达标且净收益为正，并经用户确认
P2 内容索引、目录、临时整页
  → P3 v2 协议与 capabilities 协商及 P/D 端到端交接
  → P4 组批 → P5 系统质量与性能 → P6 后续扩展
```

| 阶段 | 可审查交付 | 进入下一阶段的条件 |
|---|---|---|
| P0 已交付 | 默认关闭的 config/types、确定性 CPU reference、核心测试、独立 fa2 packed mask GPU 探针及说明，完整 CPU 回归 | 用户已提供并确认远端 4090 探针，授权进入 P1 |
| P1 单卡硬门禁 | 不接目录/协议的 Qwen3-8B 单请求 GPU 原型，以及 4090 单卡质量和 TTFT 净收益微基准 | 实际 fa2 支持、全选数值对照、原素材不变、阶段视图恢复通过；计入全部额外成本后净收益为正且质量达标；远端结果经用户确认 |
| P2 索引与目录 | 准确素材登记、有界页对齐内容索引、原子 claim、联合计费、源水位诊断、临时整页与故障回收 | 本次用户明确授权工程实施；保持默认关闭，CPU 真 SHM/目录及多进程测试通过，普通路径不退化；不据此自动放行 P3 |
| P3 协议与端到端交接 | v2 描述符、capabilities 协商、最终 KV D2H、adopt、D 私有安装、全部缓存隔离点 | 只能在 P1 硬门禁确认后且 P2 契约就绪后启动；双 GPU 生命周期 smoke 和准确路径污染回归通过 |
| P4 组批 | 多融合请求 whole-prompt batch、逐请求选择与取消、普通请求公平调度 | 并发和容量回归通过，实际 batch、D 并发和额外搬运可解释 |
| P5 系统验收 | 新非前缀负载、比例/检查层扫描、重复运行、CPU/GPU 分段及质量报告 | 质量达到预先确定的阈值，报告净收益和退化，不筛掉过载档 |
| P6 后续扩展 | 任意 1-token 非页对齐匹配与 scatter、真正融合 Chunked Prefill、层间恢复重叠；需要时另设计近似 KV 持久化 | 每项独立契约、回归与实机证据 |

未经用户确认 P1 的实机结果，禁止修改 `shared_handoff_directory.py`、
`shared_dram_directory.py` 和 `pool_handoff_protocol.py`。探针通过只代表后端能力已确认，
不等于模型质量或完整 TTFT 净收益已通过，也不构成启动 P2/P3 的授权。

2026-12-02 用户在讨论 P1 RTX 4090 合成实验的收益与退化后，明确要求实施 P2。
本次以该指令授权建设默认关闭的索引/目录基础设施，允许修改两个目录文件；不把它解释为
有标签任务质量已通过。`pool_handoff_protocol.py` 继续保持 v1，P3 未授权。
原先的自动晋级质量/净收益门禁不因 P2 工程开发而改写。

随后用户明确要求“现在开始 P3”，授权 v2 协议、能力协商、单请求 P/D 服务路径和缓存隔离的
默认关闭实现。P3 的本地完成不等于双 GPU smoke 或质量/性能验收。
随后用户报告远端 `GPU_SMOKE_PASS` 并明确要求进入 P4；按该授权实现多请求组批，
不据此把未冻结的质量策略或系统净收益门禁记为通过，也不自动开始 P5。

### 13.1 本轮 P0 已实现的边界

[config.py](../../python/minisgl/recompute/config.py) 的 `RecomputeConfig.enabled` 默认关闭；
它是离线参考配置，尚未增加服务 CLI 或注册在线执行器。
[types.py](../../python/minisgl/recompute/types.py) 只包含 P0 所需的 `LayerKV`、
`RecomputePlan`、`ReferenceResult` 和请求缓存策略；第 4 节更完整的在线对象仍为后续设计。

[reference.py](../../python/minisgl/recompute/reference.py) 提供 `make_reference_model()`、
`full_prefill()`、`selective_prefill()` 及显式原位置 `causal_attention()`。它使用独立种子的
小型 CPU GQA/RMSNorm/RoPE/SwiGLU 模型，不读 Qwen 权重；张量创建显式指定 CPU，不继承
外部默认设备，也不访问 serving Context。结果包含各层私有 KV、最后 Prompt token 的 logits、
各层 Query/写入位置及回退原因。实际融合始终标记 `REQUEST_ONLY`，包括全选端点。

素材输入必须已处于目标位置的 Norm/RoPE 坐标；源查找、re-RoPE、DMA、页分配及真实 Batch
阶段适配均未实现。测试可用较短的整页合成素材降低运行成本，这不改变 P2 的 256-token 源登记规则。
关闭、命中不足、目标未页对齐、超长、检查层不可用或素材缺失时，执行全 Prompt 准确 CPU 回退；
输入越界或已提供素材形状/dtype 非法则在写入前报错。所有输入素材只读，输出拥有独立存储。

专项验证位于 [test_recompute_reference.py](../../tests/core/test_recompute_reference.py)；
[test_recompute_probe.py](../../tests/core/test_recompute_probe.py) 仅检查探针入口和失败 JSON。
这些测试均不构成 Qwen3-8B 质量或真实 GPU 性能证据。

2026-12-01 本轮按第 12 节完整命令实测，退出码 0：

```text
809 passed, 19 skipped, 117 subtests passed in 81.30s (0:01:21)
```

完整日志：`/tmp/minisgl-recompute-p0-20261201-cpu-unrestricted.log`。
首次受限沙箱运行出现失败与停滞后中止；独立最小复现确认沙箱内创建本机 socket 报
`PermissionError: [Errno 1] Operation not permitted`，上述结果来自获准在沙箱外按相同命令的完整重跑。
新增参考测试 44 项、探针入口/失败报告测试 3 项均包含在上述结果中。
上述 P0 交付时仅有本地 CPU 验证，随后用户补充并确认远端 RTX 4090 两组探针 PASS：
CC 8.9、Torch 2.9.1+cu128、CUDA runtime 12.8、FlashInfer 0.7.6。含准备的短序列单层流程
没有净收益，不能当作模型净收益通过。早先 5090 报告单独保留参考身份。
用户已授权进入 P1；实现边界、微基准命令与门禁见 [P1 说明](selective_kv_recompute_p1.md)。

### 13.2 P0 轻量 FlashInfer GPU 探针

独立入口为 [probe_flashinfer_recompute_mask.py](../../tools/pd/probe_flashinfer_recompute_mask.py)，
运行命令、JSON 结果和判定规则见 [探针说明](flashinfer_recompute_probe.md)。脚本不加载模型权重，
只对当前 FI 同构的 `BatchPrefillWithPagedKVCacheWrapper(..., kv_layout="NHD", backend="fa2")`
执行小规模算子检查。沿用物理页展平后的逻辑 `page_size=1` token-slot 视图。

探针必须记录服务器实际 torch/flashinfer/CUDA 版本、4090 型号、dtype、GQA 和位置参数，验证
`packed_custom_mask` 对非连续 Query 的 `allowed(p,j)=(j<=p)` 数值正确性。
默认 `causal=True` 的 sparse-Q 运行只作为耗时和错误遮罩反例；正确输出应与原位置显式参考比较，
不能以默认后缀因果输出作为 sparse-Q 的数值真值。另对 full-Q packed 与 full-Q 默认因果进行对齐。

耗时至少区分 CUDA Event 的 kernel run、mask 打包、plan 与包含额外准备的 wall 时间。
脚本不支持、数值失败或 GPU 不可用时不得报告 PASS；本地语法、help 或 CPU 逻辑检查不代表 GPU 通过。
P0 报告完整 CPU 回归的本轮实测输出后停止，等待用户在远端执行并确认。

### 13.3 P1 4090 单卡质量与净收益微基准

P1 使用指定素材和请求私有 GPU KV，在单张远端 4090 上读取现有只读 Qwen3-8B 挂载。
与同输入、同权重、同精度、同 eager 条件的完整准确 Prefill 比较。必须计入素材 H2D、re-RoPE、
评分/top-k、mask 打包、plan、同步、模型计算与首 token 采样及 CPU 返回的额外成本；仅比较后续层
kernel 不构成净收益。单卡微基准将 TTFT 定义为同主机请求输入准备开始到首 token 回到 CPU，
明确它不包含尚未接入的代理、D2H 交接和 Decode；该净收益是进入 P2/P3 的必要条件，不代表系统收益已成立。
如排除素材构建/预填充成本，必须说明其跨请求摊销前提，同时提供无命中与低命中负对照。

报告 `r=1` 的逐层 KV/logits 及 greedy 对照、低比例重算的任务质量与 teacher-forcing logits、
原素材零修改、阶段视图异常恢复，并给出多次运行的 TTFT 分布与差值。质量阈值在测量前约定，
不根据观察到的性能倒推；“存在净收益”不能由单个有利样本或仅 GPU Event 时间证明。
远端结果质量达标、完整测量路径净收益为正且经用户确认，才允许建设内容索引、目录和新协议。

每项行为修改先建立参考/回归，再实现并保留失败到通过的证据。P0/P1 均不接入现有线上执行路径。
P1 只提供显式启用的离线执行器和基准；用户选择先提供可配置策略，未指定策略时不自动判定达标。
P1 交付时尚未获准实施 P2/P3。随后用户提供 RTX 4090 的 `96c5537` 合成运行与原始样本，
观察到长输入高覆盖收益以及短输入/低覆盖退化，但没有冻结有标签任务策略，质量仍为 UNASSESSED。
该轮仅 P2 默认关闭基础设施获得用户明确授权；后续 P3/P4 授权记录见本节，
不以 CPU/mock 结果替代远端门禁。

### 13.4 P2 默认关闭基础设施

本阶段新增有界 256-token 源块/16-token 目标匹配索引、准确 READY 源登记、原子素材/输出
准入、源与交接联合计费及阻塞诊断、临时整页全生命周期、独立源 H2D 完成释放控制器，
以及保留原 seq/回执语义的本机目录扩展 RPC。详细契约与验证记录见
[selective_kv_recompute_p2.md](selective_kv_recompute_p2.md)。

目录功能默认关闭，没有 launcher 开关、WorkerService/Scheduler 接入或 v2 P/D 描述符。
素材 GPU 恢复和准确缓存的全部服务发布隔离仍待后续阶段；P2 返回值不能直接交给当前在线 D。
完成 P2 后停止，不自动开始 P3、推送 GitHub 或部署服务器。

本轮完整 CPU 回归实测：`946 passed, 19 skipped, 117 subtests passed in 88.85s`，
日志 `/tmp/minisgl-recompute-p2-20261202-cpu-final.log`；不构成 GPU/质量/性能验收。

### 13.5 P3 显式授权的单请求交接

P3 在用户后续授权后实现：严格 v2 与独立诊断 schema、P/代理/D/目录能力协商、源 H2D 提前
释放、借用已有权重的单请求 h=0 执行、最终私有 KV 交接、D 私有安装及准确缓存发布隔离。
新增参数与待远端执行的双 GPU smoke 见 [P3 说明](selective_kv_recompute_p3.md)。
v1 解析和旧传输兼容性继续回归，原 E0/E1/E2 保持独立，不自动开始 P4 或推送部署。

本轮完整 CPU 回归实测：`1037 passed, 19 skipped, 117 subtests passed in 85.70s`，日志
`/tmp/minisgl-recompute-p3-20261202-cpu-final.log`。P3 工程实现完成不等于 GPU 功能或质量通过。

### 13.6 P4 显式授权的多请求组批

P4 执行器将异长请求串为一次真实模型前向，每请求独立评分/选择、原位置遮罩、KV 页和最后行
映射；Layer 0/检查层仍全量写 KV。联合采样一次，每请求长度推进一次。
服务按完整 Prompt token budget 和请求数聚合，准确/融合 batch 轮转，保留取消与异常的完成屏障。
源 H2D 完成即异步归还源额度，取消不应阻断已有安全释放任务的重试。

新增批次诊断与 D 实际 Decode 行数/墙钟观测，提供要求真实 batch_size>=2 的独立双 GPU 探针。
参数、测试输出、观测口径与远端命令见 [P4 说明](selective_kv_recompute_p4.md)。
P4 交付时 GPU 验证尚未运行；用户随后报告 `GPU_BATCH_SMOKE_PASS`，完整 JSON 待归档。
用户已授权 P5，不因 P4 smoke 或 CPU 数值与资源回归通过而认证 GPU 性能或近似质量。

### 13.7 P5 显式授权的系统实验与诊断

新增固定 raw-token 全源覆盖校验、独立 SSE 前端、单策略/单负载/单重复运行器与离线报告。
r=1 校验与正式测量分开，source-only 默认拒绝旧池与重复目标，先源预填充/重算 warmup，
准确目标参考放在 r=1 阶段末尾；源和策略原文件在发请求前按原字节冻结并记录 SHA。
Poisson 保留全部到达、失败、部分输出和排空，客户端取消先等 HTTP 排空再保存原始记录。
默认不判定质量通过；阈值必须预声明，数据不足或事后策略只报告 UNASSESSED/失败。

额外 profile 开关默认关闭，CPU 提交墙钟与 CUDA Event span 在原尾屏障后采集，
按批次去重，正式性能拒绝诊断混入；D 累计观测与有界采样明细分开报告。
具体文件、运行流程、统计口径与本轮 CPU 输出见 [P5 说明](selective_kv_recompute_p5.md)。
P5 工程交付不等于远端系统验收，P6 不自动开始。

## 14 实验设计与发布条件

新增非前缀 workload：固定文档集合、不同顺序、按 16-token 页对齐的前置插入与位置变化及跨文档关联问题，包含无命中、
纯准确前缀和短片段对照。固定原始 token IDs；注意文本拼接后重新分词可能改变 token 边界。
素材填充和 JIT 热身在测量前完成并记录，不把 warmup 计入正式分位数。

保留原 A/B 两组和现有 E0/E1/E2 定义。功能关闭与开启使用独立运行目录，明确 B 的执行策略；
近似质量实验不能混入原 full 报告。比较低并发净开销、稳定负载、接近容量及过载档，同时报告质量、
成功率、TTFT、首个 ITL、TPOT、E2E、吞吐、D 实际并发、GPU KV 页数和工作区峰值。
单请求超快但破坏组批、增加 D 压力或扩大排空时间，都需要作为系统取舍呈现。

原 `bench_ab` 中 E0 的严格比较失败仍应停止该轮，不因开启近似功能而放行。
`r<1` 使用拟新增的 `bench_recompute` 入口，仍只有 A/B 两组，但将 token 分歧、数值比较和
任务质量作为独立结果；它不声称通过原 E0。准确路径的原 full 和新增近似实验分别保留报告与配置。

候选扫描可从检查层 1/2、比例 0.1/0.15/0.3/1.0 开始，这些只是实验点。
任何质量下限或性能目标都不从 LMCache 论文倍率推导；重复运行并保留 seed、版本、模型配置、
来源计划与实际 NUMA 信息。32 GiB 池、GPU 自动 KV 和临时页的竞争也要记录。
首版不以任意 1-token 偏移命中作为收益来源，该类负载在 P6 完成后单独开启。

合入条件为 P0 至 P5 所需检查完成、功能关闭无行为回归、真实 GPU 证据可复核、质量取舍清楚，
且开关仍默认关闭。回滚通过关闭功能回到原准确路径；已经开始的融合请求须先安全排空。
不在本方案中自动提交、推送或部署服务器。

## 15 参考资料

- [共享池交接](shared_pool_handoff.md)、[共享历史 KV](shared_dram_cache.md)、[多请求调度](batching.md)、[页面哈希](prefix_index.md)。
- [48 GiB 服务器实验定义](../../tools/pd/bench_ab/SERVER_4090_48G.md)。
- [LMCache MP 设计的固定版本](https://github.com/LMCache/LMCache/blob/952ac99251237e158f4ca1573df64a15cfac8989/docs/design/v1/multiprocess/modules/blend.md)；[本地副本](../../../LMCache/docs/design/v1/multiprocess/modules/blend.md)用于相邻工作区查阅，不是本项目运行时依赖。
- [公开 LMCBlender 参考实现](https://github.com/LMCache/LMCache_inprocess/blob/15b228deff8a22293526505581c29d7ccc4e4725/lmcache/inprocess/v1/compute/blend/blender.py)。
- [CacheBlend 论文](https://arxiv.org/html/2405.16444v2)。
- [FlashInfer Paged Prefill API](https://docs.flashinfer.ai/api/attention.html#flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper.plan)，在线版本不能替代服务器实际环境核验。
