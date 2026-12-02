# P1：RTX 4090 单卡 Qwen3-8B 原型与净收益微基准

更新日期：2026-12-02（Asia/Shanghai）。本阶段交付默认关闭的离线执行器和微基准；没有接入在线
服务。本页记录 P1 交付时的边界；之后新增的 P2 基础设施见 [P2 说明](selective_kv_recompute_p2.md)，
P1 执行器没有接入它，P3 协议仍未实现。RTX 4090 合成运行已由用户补充，质量门禁仍为 UNASSESSED。

## 已确认的 P0 前提

用户提供的两份远端报告均标识 `NVIDIA GeForce RTX 4090`、compute capability `8.9`；
24 GB 容量来自用户确认。Torch `2.9.1+cu128`、CUDA runtime `12.8`、FlashInfer `0.7.6`，
BF16、32/8 个 Q/KV heads、head_dim 128，原位置遮罩、数值、packing/padding 与反例全部 PASS。

| P0 单层中位数，ms | 512/96 | 513/97 |
|---|---:|---:|
| full causal CUDA run | 0.126976 | 0.099280 |
| sparse packed CUDA run | 0.072704 | 0.079728 |
| full causal plan+run | 0.252900 | 0.231074 |
| sparse mask+pack+plan+run | 0.333060 | 0.348479 |

CUDA run 缩短 42.7%/19.7%，含准备的单层流程反而增加 31.7%/50.8%。这是当前小规模探针的
观察，不是完整模型 TTFT。早先 5090 的报告只作独立参考，不替代这次 4090 门禁，也不混入旧 A/B。

## 实现与范围

- [executor.py](../../python/minisgl/recompute/executor.py) 借用现有 Qwen3 模型和算子。
  Layer 0 对整 Prompt 执行；零基检查层默认 Layer 1，在旧 K 覆盖前评分，再全量写入新 K/V，
  仅裁剪本层 Q/Attention/O/MLP 和 residual；后续层对同一集合 S 计算并更新 K/V。
  miss 和最后 Prompt token 必算，optional top-k 的并列项按原位置稳定选择。
- [attention.py](../../python/minisgl/recompute/attention.py) 使用 NHD/fa2、逻辑 page_size=1。
  每请求 dense/sparse 各规划一次，稀疏 mask 和 metadata 跨后续层复用；因果条件严格为 j<=p。
  原物理 16-token 页保持不变，pinned planner staging 复用前等待完成事件。
- [runtime.py](../../python/minisgl/recompute/runtime.py) 在新进程中只加载一份本地模型，TP=1、
  BF16、eager，创建定量私有 KV 池，不创建分布式进程组、服务或 Radix。
  素材由准确 source Prefill 产生，D2H 成为只读 pinned CPU KV。仅匹配片段被批量 H2D，
  K 按实际模型 RoPE cache 做位置差旋转，V 保持原值；两个 pinned staging 槽复用前等待 DMA。
- 执行阶段创建独立 Batch/Context 视图，正常、异常和取消均恢复原 Context；不原地改原 Batch/Req，
  不推进请求长度。融合结果及其后续 token 保持 REQUEST_ONLY，不发布到任何准确缓存。
  失败且排空未成功时保留 GPU/DMA 所需强引用，并阻止复用；成功完成屏障后才释放。

首版只支持 dense Qwen3、无 RoPE scaling、单请求整 Prompt、`h=0`，Prompt 最长 8192 tokens。
非零准确前缀、Chunked Prefill、TP>1、MoE 等明确拒绝。准确后续单 token 前向用于 teacher forcing
和自由 greedy 生成，继续读取该请求私有 KV；它不会把近似历史重新认证为 EXACT。

源片段从 0 开始按非重叠 256-token 块登记，源起点按 256 对齐；目标起点按 16 对齐，长度为 256
的倍数，目标范围不重叠，并逐 token 确认 source/target 内容相等。内容查找、共享池 pin/额度及其
busy 诊断属于 P2，当前只有显式片段映射，没有声称实现这些目录行为。

## 显存和本地模型约束

P1 会读取现有只读挂载 `/root/fshare/models/Qwen/Qwen3-8B`，不下载或复制权重到本地盘。
只接受已有 `config.json` 和 safetensors 的本地目录；配置和 tokenizer 使用 local_files_only。

GPU KV 按最长 Prompt 加后续 token 预算，不按重算比例缩小。启动先估计 BF16 权重、加载临时量、
KV、staging、mask/评分和工作区；加载后再次核对余量。默认另留 2 GiB 激活/运行时余量。
这是预检估算，不是 24 GB 卡的实测峰值承诺。放不下会报 ERROR，不会静默缩短输入或改精度。
报告包含容量预算、实际显存总量、已分配/预留峰值。CPU 素材和校验快照也需要额外主存。

## 先运行小规模检查

代码同步到服务器后，在现有 GPU Python 环境、仓库根目录运行。下面的准备命令只读取 tokenizer，
输出固定原始 token IDs，不加载模型权重：

```bash
cd /root/MoonCake_SGlang
source .venv/bin/activate
python tools/pd/bench_recompute/make_workload.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --lengths 512,2048 \
  --output /tmp/minisgl-p1-smoke-workload.jsonl
```

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
python tools/pd/bench_recompute/run_single_gpu.py \
  --enable-recompute \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --workload /tmp/minisgl-p1-smoke-workload.jsonl \
  --output-dir /tmp/minisgl-p1-4090-smoke \
  --ratios 0.15 --rounds 1 --iterations 2 --warmup 1 --quality-tokens 4
```

默认关闭；不传 `--enable-recompute` 不建立执行资源。模型基准要求 JSON 设备名为标准 RTX 4090。
已有输出文件/目录拒绝覆盖。首次 GPU/JIT 编译可能较长；小规模检查本身不构成净收益硬门禁。

## 正式合成对照

准备全长度负载，再使用默认三轮、每轮十个 paired samples，随机交错准确/选择性顺序：

```bash
python tools/pd/bench_recompute/make_workload.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --lengths 512,2048,4096,8192 \
  --output /tmp/minisgl-p1-workload.jsonl

TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
python tools/pd/bench_recompute/run_single_gpu.py \
  --enable-recompute \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --workload /tmp/minisgl-p1-workload.jsonl \
  --output-dir /tmp/minisgl-p1-4090-full \
  --ratios 0.15,0.3 --rounds 3 --iterations 10 --warmup 2 --quality-tokens 16
```

每种长度都有 nohit、lowhit、highhit。nohit 走完整准确回退且保留规划成本；lowhit 只给一个片段，
highhit 给全部片段。512-token 的 low/high 覆盖相同，因为只能容纳一个源片段，不能当两个独立证据。
合成数据只用于固定输入数值与性能对照，没有任务标签，不能单独证明真实任务质量达标。

## 输入和质量策略

外部任务集使用 JSONL，每行字段如下；所有 token IDs 均为同一模型域下的原始整数 ID：

```text
id                     唯一 case ID
source_token_ids       准确素材 Prompt 的 token 列表
input_token_ids        本次目标 Prompt 的 token 列表
matches                [{source_start, target_start, length}, ...]，可为空
purpose                synthetic 或 quality
teacher_token_ids      可选，长度必须等于 --quality-tokens
expected_token_ids     quality 必填：任务期望输出的 token 前缀，长度不超过 quality-tokens
```

相同 source 的多个目标可重复使用片段，但本原型每个 case 单独构建 source，不跨 case 偷用 GPU 缓存。
未知字段、内容不等、越界、目标重叠及不对齐立即拒绝。
没有显式 teacher 序列时，使用准确路径生成的固定 greedy 序列，随后两路径在相同历史下比较 logits。
另记录两路径各自自由 greedy 输出，固定输出长度、忽略 EOS，不把 teacher forcing 的一致误当自由生成一致。
任务指标是 `expected_token_ids` 的精确前缀匹配，不声称覆盖语义等价或开放域评测。

用户已选择“先提供可配置策略，暂不自动判定达标”。因此默认无 policy，报告 `gate.status=UNASSESSED`。
如要启用候选判定，必须在性能测量前准备 `--quality-policy` JSON，下面仅解释字段，不预设可接受数值：

| 字段 | 意义 |
|---|---|
| max_mean_kl | 相同 teacher 历史下 KL(exact || selective) 的每 case 均值上限 |
| min_teacher_top1_agreement | teacher-forcing 每 case top-1 一致比例下限，0..1 |
| min_exact_task_accuracy | 准确基准在有标签任务集上的最低准确率，0..1 |
| max_task_accuracy_drop | 近似任务准确率相对准确基准最多下降的比例，0..1 |
| min_quality_cases | 最少有标签任务 case 数 |
| required_benefit_case_ids | 必须展示净收益的预先指定 case ID 列表 |
| min_ttft_reduction_pct | 这些 case 的中位 TTFT 最低改善百分比 |

策略原文与 SHA-256 在 GPU 运行前保存，case ID 必须存在。每个比例均独立验证质量与所选性能 case；
还要求至少三轮均有正的中位配对节省、within-run paired bootstrap 95% 下界为正。
该区间不等于跨机器/跨运行的统计保证；所有负对照和退化档仍完整报告。
缺项、非有限数值、标签不足、准确基准过低或不满足阈值均不能通过。

## 计时与结果解释

TTFT 定义为同主机预分词请求的 CPU 输入准备开始，到 greedy 首 token 返回 CPU。
准确侧计入其原始模型路径；选择性侧计入映射内容复核、位置计划、CPU gather、素材 H2D、re-RoPE、
评分/稳定选择、mask/pack/plan、全部模型计算、同步与采样。正式样本不捕获逐层 KV，不插逐层计时事件。
Runtime 的恢复 Event 与显式 finite 检查等原型开销保留在正式 TTFT 内，没有从读数中扣除。

素材准确 Prefill 和 D2H 快照在测量前构建并单独记时，按跨请求复用摊销；如果实际没有这种复用，
不能用此稳态 TTFT 声称净收益。未来索引查询、代理网络、最终交接 D2H、D 准入/H2D/Decode 均未接入。
这里的 TTFT 是进入 P2/P3 的单卡必要条件，不是现有 P/D 系统的客户端 TTFT。

每个 case 先执行 r=1，按 `--exact-atol/--exact-rtol`（默认均 0.05）的固定容差比较逐层 K/V、logits
和 greedy 首 token，失败即 ERROR；不根据结果自动放宽。随后重新完整准确 Prefill，确保基准后续
生成使用准确 KV，而不是刚刚 r=1 校验留下的池内容。CPU SHA-256 在计时外检查素材零修改。

输出包括：

- `report.json`：设备、版本、代码/输入哈希、预算与峰值、r=1 各层比较、teacher-forcing KL/top-1、
  两路径自由输出、任务匹配、paired TTFT 分布及回退信息。
- `samples.jsonl`：逐对顺序、每请求 TTFT、prepare/restore/forward+sample 分段和拷贝字节等原始数据。
- `policy_before_run.json`：运行前冻结的策略；无策略时为 null。

`status=COMPLETE` 只表示全部请求与检查流程完成。无策略时 gate 为 UNASSESSED，有策略且满足全部
要求时最多为 CANDIDATE_PASS；`promotion_authorized` 始终 false。任何错误保存 ERROR 和已完成的
原始样本，非零退出；不把缺失样本从成功分母中悄悄删除。

P1 原定在远端结果确认前冻结三个目录/协议文件。用户审阅后明确授权实施 P2，当前允许修改两个
目录文件以交付默认关闭的基础设施，`pool_handoff_protocol.py` 仍保持原样；不启动 P3，不更改
旧 E0/E1/E2，也不把合成运行视为真实任务质量通过。

## 本轮本地验证记录

2026-12-02 按既有完整 CPU 入口实测，退出码 0：

```bash
TVM_FFI_DISABLE_TORCH_C_DLPACK=1 PYTHONPATH=python \
.venv/bin/python -B -m pytest \
  tests/disagg tests/integration tests/core tests/misc tools/pd/bench_ab/tests \
  -q -o addopts='' -p no:cacheprovider
```

```text
869 passed, 19 skipped, 117 subtests passed in 76.19s (0:01:16)
```

完整日志：`/tmp/minisgl-recompute-p1-20261202-cpu-final.log`。
本轮新增 60 项 CPU 测试，位于 `tests/core/test_recompute_executor.py`、
`test_recompute_runtime.py` 和 `test_recompute_benchmark.py`。它们覆盖独立小模型的逐层 KV/logits、
检查层全写后裁剪、阶段 metadata/Context 隔离、素材只读、批量恢复、失败 DMA 强引用、
准确基准在 r=1 后重建 KV、teacher history、输入契约和质量/性能门禁完整性。
这些 CPU/fake Event/driver control-flow 检查不构成真实 CUDA、Qwen3-8B 质量或性能验证。

两个入口的 `--help` 已验证。真实 CPU-only 入口实测非零退出并保存 ERROR：
`CUDA unavailable; no P1 GPU/model validation performed`。没有下载或加载模型权重。
语法、文档本地链接、代码 whitespace 和三个冻结文件与 HEAD 一致的检查通过。
