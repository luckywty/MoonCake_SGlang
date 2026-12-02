# P2：非前缀素材索引与共享目录基础设施

更新日期：2026-12-02（Asia/Shanghai）。用户在审阅 RTX 4090 的 P1 合成实验后明确授权实施 P2。
这项工程授权不改变 P1 的 `UNASSESSED` 质量状态，也不构成 P3 或线上部署授权。
本页记录 P2 交付时的边界；用户随后明确授权的 P3 接入见 [P3 说明](selective_kv_recompute_p3.md)。
本阶段保持默认关闭，不接入 WorkerService、Scheduler 或 P1 GPU 执行器，不修改 v1
`HandoffDescriptor`、五段 timing 白名单、原 E0/E1/E2 或任何模型权重。

## 范围与入口

- `disagg/fragment_index.py`：配置、不可变素材/匹配对象、有界内容 Hint 索引。
- `disagg/shared_fragment_directory.py`：准确素材登记、原子源 claim 与输出额度、源读引用回收。
- `disagg/fragment_protocol.py`：本机目录扩展 RPC，独立 `fragment_version=1`。
- `disagg/fragment_copy.py`：`FragmentReadRelease`，素材 H2D 完成后的异步源额度释放控制器。
- 原目录只增加 opt-in 初始化、失效事件、联合计费、health 与新 RPC；原交接目录支持回收
  请求专用整页。普通路径与原 RPC 仍使用现有契约。

显式创建目录时启用：

```python
from minisgl.disagg.fragment_index import FragmentIndexConfig
from minisgl.disagg.shared_dram_directory import SharedDramDirectory

directory = SharedDramDirectory(pool, fragment_config=FragmentIndexConfig(enabled=True))
```

未传配置时索引关闭，内容记录、内容桶和页反向索引均不创建，不启动线程或 GPU 资源。
没有新增服务 CLI；当前 launcher 不会启用这项能力。这里只交付可组合、可测试的 P2 接口。

## 内容与准确性契约

源登记从完整原始 Prompt 的位置 0 开始，每 256 tokens 登记一个非重叠完整块，每块对应
16 个 16-token 整页。查询起点每次前进 16 tokens，只接受目标 16 对齐的完整 256-token
匹配；偏移 1/15/17 等非页对齐扩展仍属于 P6。检查层的稀疏 Query 单 token 位置不受此限制。

登记必须满足：

1. 源准确执行完成、D2H 完成屏障已通过、完整页已提交 READY；尾页不能登记。
2. `cache_policy="EXACT"`，页非 temporary、generation 和实际 SHM header 一致。
3. 域等于当前目录绑定的 `PrefixHashSpec.domain_id`，其值也是前缀链 root。
4. 用完整原始 token IDs 从该 root 重算每页哈希，逐页核对提交的源页描述符。

EXACT 声明不能绕过页身份检查，但目录不重新计算模型来认证数值；调用方仍必须使用准确来源。
当前近似执行没有接入素材登记。后续 P3 还必须完成模型与服务的全部缓存发布隔离。

索引先用 64-bit rolling fingerprint 筛选，再逐 token 确认；指纹碰撞不能产生假命中。
多个来源按非本地 NUMA 页数、稳定 source ID 和 record ID 排序；这是确定性的恢复成本启发式，
不是已标定的 NUMA 带宽模型。目标按起点升序消解重叠，同一源允许用于多个不重叠目标。
原位置相同只表示无需 re-RoPE，不证明前文相同。

默认上限：4096 条记录、每个内容 digest 4 个来源、一次查询最多检查 128 个候选、8192 个输入
tokens、20 ms 查询预算。预算包含进入查询前后的墙钟时间，不是实时调度保证；耗尽时返回已确认
的部分 Hint，其余位置按 miss 处理，并累计 `query_truncations`。目录 RPC 另固定限制输入不超过
8192 tokens、matches 不超过 128 个。单独放大 catalog 配置不放大这些 RPC 限制。

普通页被回收时，通过 generation-qualified 页反向索引精准移除受影响记录；不扫描全部目录。
Hint 不持有租约，最终 claim 必须再次检查内容、域、每个源页的 READY/generation。
目录重建从空索引开始；继续遵守必须排空旧 DMA 所有者后才能重建 SHM/目录的原有边界。

## 原子准入和输出页

目录公共方法及客户端同名方法：

```text
register_fragments(source_id, tokens, pages, domain_id, owner, cache_policy="EXACT")
    -> tuple[FragmentRecord, ...]
lookup_fragments(tokens, domain_id, exact_prefix_length=0, preferred_numa_id=None)
    -> tuple[FragmentMatch, ...]                         # 不占页、不持有 reader
begin_recompute_handoff(transfer_id, tokens, matches, exact_prefix_pages, preferred_numa_id, owner)
    -> allocated | busy                                # 全有或全无
finish_fragment_reads(grant_id, owner, drained=True)
    -> True                                             # 独立于输出交接
```

`SharedDramClient` 使用认证连接的 owner，无需传 owner；domain 默认取客户端的 domain_id。
客户端准入参数名为 `preferred_numa_id`，准确前缀默认空。页参数为无普通 lease 的规范页描述符，
准确前缀必须与目标 token 的完整前缀哈希链对应；目录会另取得交接引用。

一个目录锁内先验证所有素材和目标准确前缀，保护所有唯一源页和准确前缀，然后才淘汰/分配其余
输出页。分配失败回滚新 reader、页和额度；不能保护一半源页后无限等待。
单请求自身超过水位时直接报错；`busy` 不建立 grant，也不会要求无界重试。

成功返回：

```text
grant_id              P 固定拥有的素材源读 grant
handoff_pin_token     输出页交接身份，与 grant_id 独立
source_pages          唯一源页，lease_id=grant_id，仅作为独立素材读 capability
source_fragments      与目标排序后的 matches 对应的源记录/原位置/页表
pages / tail          完整输出页 / 可选临时尾页
write_indices         必须写入的完整输出页下标
```

`source_pages` 可以用已有 `SharedDramPool.view()` 读取 READY 素材；它们不登记在普通 reader
lease 表中，普通 `unpin()` 不能释放这些引用。恢复逻辑通过物理页身份将源记录映射到已 claim 的页。

准确输出前缀独立持有交接引用，其余完整页及尾页全部使用 `temporary=True`，不进入前缀哈希、
准确历史池或素材索引。普通 `commit_write/abort_write` 拒绝 temporary 页，统一通过交接的
commit/release 生命周期处理。D 读者仍在使用时，即使代理取消，也保留所有临时页；最后一个
交接读者完成后回收全部临时整页与尾页。源页与输出前缀重叠时两类引用分别计数。

P2 的返回字典不是 v1 P/D 描述符。虽然目录内部复用 handoff 所有权方法，客户端不能将该结果
直接送给当前在线 D；v2 描述符、能力协商、D 私有安装与缓存隔离仍属于 P3。

## 联合水位与诊断

保留 `handoff_reserved_pages` 的原语义，按整个 Prompt 页数含尾槽计费；另按每请求唯一源页数
计入 `fragment_source_reserved_pages`。同源多目标在同一个 grant 中只计一次，跨请求独立计费：

```text
handoff_reserved_pages + fragment_source_reserved_pages <= handoff_pin_limit
```

旧 `begin_handoff()` 同样遵守联合水位，原 busy 回包仍为 `{"status":"busy"}`。
新准入另给出 `source_watermark`、`handoff_watermark` 或 `capacity` 原因。
health 新增：

| 字段 | 含义 |
|---|---|
| fragment_source_reserved_pages | 尚未归还的素材源页额度 |
| fragment_source_refs | 素材专用 reader 引用数 |
| active_fragment_grants | 活跃素材 grant 数 |
| fragment_source_busy_count | 因源页联合水位而返回 busy 的调用次数 |
| fragment_source_busy_wait_ms | 已观察到的源水位阻塞累计毫秒 |
| fragment_index | enabled、记录/内容/反向页索引大小、失效/淘汰/查询截断计数 |

等待统计按 `(owner, transfer_id)` 在重试、结束阻塞或断开时结算相邻区间；没有后续调用时，
尚未结算的区间不计入该数值。等待记录有界，不持有任何页。它不是 GPU 排队或前向耗时。
普通 RPC 不附带全表 health 扫描；health 的页/引用计数仍增量维护。

## 源读完成与故障边界

所有源 H2D 读取完成的固定 CUDA Event 就绪后，应立即释放素材 grant，不等待模型 forward
或最终输出 D2H。P2 提供独立控制器：

```python
from minisgl.disagg.fragment_copy import FragmentReadRelease

# event 必须已记录在最后一次源 H2D 读取之后；shared_executor 由调用方显式管理。
release = FragmentReadRelease(client, grant_id, event,
                              resources=(source_buffers,), executor=shared_executor)
# 服务循环即使仍在等待 forward，也应持续推进：
released = release.poll()  # 非阻塞 query；就绪即异步提交释放 RPC
```

只有目录成功回执才确认归还额度。`SharedDramClient` 现有串行锁和 seq/缓存回包机制处理丢回执
重放；控制器同一时刻最多一个释放 RPC。异常或缺失回执保留资源，后续 poll 重试。
`close(timeout=...)` 返回 False 时必须继续持有并推进控制器及借用的 client/executor；不能把
超时、取消或丢失 Python 引用当作 DMA fence。未传 executor 时仅在 Event 就绪后懒建一个
显式单线程池，成功 close 后关闭；未来在线组批应传共享线程池。

socket 断开而进程仍活着时，保留素材 reader 和计费，并隔离未提交输出。确认进程死亡或调用方
显式声明 drained 后才回收。源 owner 固定为 P；输出 adopt 到代理不会转交源 owner。
源与交接读者、代理引用分别释放，互不提前撤销。完成回执表有界，迟到重放不会误减其他 grant。

P2 控制器尚未接入 WorkerService，也未提交真实 GPU H2D、re-RoPE 或 scatter；不能由 CPU
fake Event 测试宣称 DMA 已验证，更不能宣称本阶段改善了 GPU TTFT。

## 验证

专项覆盖索引边界/碰撞/稳定选源/失效、目录全有或全无准入与回滚、源页去重和联合水位、
准确前缀保护、临时整页/尾页防污染与全回收、源 owner 与输出 owner 分离、非阻塞释放、RPC
丢回执重放，以及真实 SHM/Unix socket/子进程死亡回收。真实 SHM 测试使用小型 CPU payload，
不做模型推理、CUDA 注册或 NUMA 性能验证。

完整 CPU 回归沿用：

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
.venv/bin/python -B -m pytest \
  tests/disagg tests/integration tests/core tests/misc tools/pd/bench_ab/tests \
  -q -o addopts='' -p no:cacheprovider
```

2026-12-02 本轮完整回归退出码 0：

```text
946 passed, 19 skipped, 117 subtests passed in 88.85s (0:01:28)
```

完整日志：`/tmp/minisgl-recompute-p2-20261202-cpu-final.log`。本轮新增 77 项测试；其中 P2 专项
加原交接目录兼容性的一次检查为 `83 passed in 12.45s`，完整回归已包含这些测试。
测试先建立再实现：索引/RPC/释放控制器最初因模块缺失失败，真实 SHM 集成最初因目录尚无
`fragment_config` 接口失败。实现后先在沙箱内得到 71 passed、4 个 socket 权限失败；确认
`PermissionError: Operation not permitted` 来自沙箱后，获准在沙箱外运行同组检查，75 项通过。
随后补充丢回执重放覆盖并完成上述最终完整回归，没有把权限失败当成功或直接跳过。

AST、`git diff --check` 和文档本地链接检查通过；`pool_handoff_protocol.py` 与 HEAD 字节一致。
这些结果不构成 CUDA、真实模型质量、NUMA 带宽或 TTFT 收益验证。
P2 已交付，P3、P4 和新的 GPU/质量实验需要后续任务继续推进。
