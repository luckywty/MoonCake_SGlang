# 长度 × 素材覆盖率实验工具

实现依据为[实验设计](length_coverage_experiment.md)。本文描述实验工具，B 组内的 GPU 实测结果见
[1K–4K 选择性重算实验总结](results/length-coverage-1k-4k-20261214-01/README.md)。
选择性重算继续默认关闭，原 P5 工作负载、E0/E1/E2 和严格 v1/v2 描述符保持兼容。

## 入口与冻结数据

| 入口 | 用途 |
|---|---|
| `make_length_coverage_workload.py` | 本地 tokenizer 生成固定源、16 格正式目标和 held-out warmup |
| `run_length_coverage.py` | 默认保存计划；显式 `--execute` 才启动新服务并执行请求 |
| `report_length_coverage.py` | 审计原始文件，输出逐 repeat JSON、A/B 热图和 B 机制对照 |
| `run_system.py` | 单个 cell/group/strategy/repeat 的底层 runner，旧调用继续可用 |

所有入口位于 `tools/pd/bench_recompute/`。生成器只读取 tokenizer，不加载、下载或复制模型权重。
manifest 使用独立 schema，原工作负载仍使用 `nohit` / `nonprefix`，不新增 `cov25` cohort。

默认生成 N=1024/2048/4096/8192 × C=0/25/50/75%，每格16个正式目标、8个 held-out 目标。
所有格使用相同8192-token源，包含32个不同的256-token块。目标块从位置16开始，不重复源块，保留 miss 尾部。
同 N 的目标家族在提高 C 时逐步增加相同顺序的源块；其余 miss 内容和首16 tokens不变。
输入覆盖检查包含固定源及其它 warmup/正式目标可能准确登记的完整块。

```bash
cd /root/MoonCake_SGlang
source .venv/bin/activate
export PYTHONPATH=python
export TVM_FFI_DISABLE_TORCH_C_DLPACK=1

python tools/pd/bench_recompute/make_length_coverage_workload.py \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --output-dir /tmp/minisgl-length-coverage-inputs
```

输出目录必须不存在。`manifest.json` 包含整数 N/H、文件字节 SHA、源 token SHA、固定预算及 experiment_id。
每格分别保存 `n{N}-h{H}-formal.jsonl` 和 `n{N}-h{H}-warmup.jsonl`。
覆盖率解析为精确分数：如 `--lengths 512 --coverages 0,0.5` 可生成辅助点；512的25%直接报错，不做取整。
辅助配置不能冒充默认主矩阵。suite 固定要求每格16个正式、8个 warmup；保留 KV 上界超过32 GiB的输入会被拒绝。

## 先检查计划，再在远端执行

下面命令仅写计划，不读取 GPU 状态、不启动服务；模型路径在此阶段可以是远端路径。

```bash
python tools/pd/bench_recompute/run_length_coverage.py \
  --manifest /tmp/minisgl-length-coverage-inputs/manifest.json \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --official-repo /tmp/minisgl-official-9a91cfaf \
  --phase pilot --output-dir /tmp/minisgl-lc-pilot-plan
```

审阅 `plan.json` 中的 argv 数组。执行时使用新输出目录并显式增加 `--execute`。
默认 CPU 分配沿用设计：P=33–38/node4、D=49–54/node6、前端与客户端=31,39。
实际分配变化时，通过 `--prefill-cpus`、`--decode-cpus`、`--frontend-cpus` 和两个
`--*-cpu-numa-node` 参数更新；预检拒绝超出当前进程允许集合或不属于所声明节点的 CPU。
GPU 内存节点从真实 PCI/NUMA 拓扑读取，不用 CPU 节点冒充。A 不额外套 worker-only taskset。

`--gpus` 默认 `0,1`；`--port`、`--base-control-port`、`--official-port` 可改变控制端口。
预算固定为每卡1024页、context9216、Prefill/recompute8192、16请求行、B的P工作区512 MiB、DRAM32 GiB、batch wait2 ms。
按实际 Worker 实现，稀疏工作区仅在P预留，D的health对应值为0。
准确机制对照也启用 B 功能并保留相同工作区。当前预检记录 GPU UUID/显存/功耗/频率/驱动、NUMA、CPU允许集合、
RAM、SHM、memlock、cgroup额度和软件版本；这些检查不承诺8K激活峰值一定能运行。
memlock 数值仅作诊断，不单独判失败；Worker 启动时必须对完整共享池的全部段执行 CUDA 注册，
实际注册失败仍停止启动，不允许退化到未锁页内存。
包含A的阶段要求官方 checkout 已存在、干净且固定于 `9a91cfaf`；本入口不创建或更新其它仓库。

## 分阶段运行

每条命令自行按顺序启动 Workers、等待 ready、启动前端、运行客户端，然后先停止前端再停止 launcher。
每个 cell/group/strategy/repeat 使用新进程和新池；不使用 carried cache / repeated target 放宽约束。
不需要手动保留三组终端，也不要同时运行 A/B 占用同一对 GPU。

1. Pilot：16格 × 8目标 × A/B =256条正式请求；它是流程与容量检查，不认证未运行的目标。
2. r=1：16格 × 16目标 ×（r=1＋准确参考）=512条门禁请求。所有 r=1 目标完成后才发准确参考。
   准确参考显式使用 `force_full_prefill`：P 从零执行普通准确前向，P/D 均使用新的请求私有 KV，
   不复用目标的 GPU/共享池前缀，也不发布参考 KV。这样零命中回退不会与已缓存目标的续算路径比较；
   仍逐 token 严格比较全部64个输出，v2 诊断 metrics 必须确认 `accurate_full_prefill_tokens=N`。
3. 主矩阵：16格 × 16目标 × 3 repeats × A/B =1536条正式请求。
4. 机制对照：N=1024/8192、C=0/25/75%，B准确策略额外288条，复用主矩阵 B selective 数据。

在远端人工选择合适时机执行：

```bash
python tools/pd/bench_recompute/run_length_coverage.py \
  --manifest /tmp/minisgl-length-coverage-inputs/manifest.json \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --phase pilot --output-dir /tmp/minisgl-lc-pilot --execute

python tools/pd/bench_recompute/run_length_coverage.py \
  --manifest /tmp/minisgl-length-coverage-inputs/manifest.json \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --phase r1_gate --output-dir /tmp/minisgl-lc-r1 --execute

python tools/pd/bench_recompute/run_length_coverage.py \
  --manifest /tmp/minisgl-length-coverage-inputs/manifest.json \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --phase measure --gate-root /tmp/minisgl-lc-r1 \
  --output-dir /tmp/minisgl-lc-main --execute

python tools/pd/bench_recompute/run_length_coverage.py \
  --manifest /tmp/minisgl-length-coverage-inputs/manifest.json \
  --model-path /root/fshare/models/Qwen/Qwen3-8B \
  --phase mechanism --gate-root /tmp/minisgl-lc-r1 \
  --output-dir /tmp/minisgl-lc-accurate --execute
```

非默认官方 checkout 路径时，为上述执行命令都补充 `--official-repo`。
正式 measure/mechanism 会先审计 `--gate-root` 的原始 samples、参考链接、64-token长度、输入SHA及实现SHA，
覆盖不足或代码版本不同则不启动服务。
`--cells n1024-h0 n8192-h6144` 可做显式子集，`--repeats 1` 可减少重复；这些运行不是完整主矩阵。
repeat0/2顺序 A→B，repeat1为B→A；A/B使用相同输入和 shuffle。

诊断使用新目录及 `--phase diagnostic --execute`，默认选1024的0%/75%和8192的75%。
只有该阶段启用 `--pd-recompute-profile`。诊断请求不进入正式测量分位数。

## 单格 runner 与观测口径

直接使用 `run_system.py` 时，以 `--experiment-manifest manifest.json --cell-id n1024-h256`
选择格，`--workload` 必须匹配该格的正式文件。此时 `--warmup` 由 manifest 的 held-out 文件替代，
不是对源重复请求；预热与正式请求同N/H、同策略、同64输出，且均为c1。
`--experiment-phase` 区分 pilot/measure/mechanism/r1_gate/diagnostic，避免同 repeat/job-0 跨阶段碰撞。

B准确机制使用 `--b-strategy accurate --experiment-phase mechanism --enable-recompute`，请求 policy=None。
其 ratio=None，统计为主动准确执行，不计为“请求重算后的回退”。A/B主矩阵使用默认 selective 标签；A实际执行官方准确路径。
A固定源分别预填充两个 Unified，并保存响应 `X-Bench-Backend` 证据；B检查512个源页 READY及32种块内容。

每个原始请求记录实际 matched/selected tokens、真实 P batch、回退原因、服务墙钟、原五段 timing及复制 payload：

- `fragment_restore`：源 H2D，在源读完成屏障后计数。
- `exact_prefix_restore`：普通准确前缀恢复，如未发生则未知项为 null。
- `prefill_offload`：P最终 D2H，既有完成屏障后计数。
- `decode_install`：D安装 H2D，在复制和 token table 安装完成后透传。

每项为 payload/local/remote 字节，local相对该 Worker 的真实GPU内存节点；不含目录头或GPU内部 staging 搬运。
`logical_kv_bytes` 是完整上下文大小，单列保存，不能当成实际传输字节。
v1 回退原因使用可选观测信封透传，严格描述符 schema 与五段计时不扩字段；未知值为 null。
CPU/GPU profile span、Decode墙钟及进程生命周期 allocator 高水位继续遵守原 P5 解释边界。

## 汇总与归档

```bash
python tools/pd/bench_recompute/report_length_coverage.py \
  --manifest /tmp/minisgl-length-coverage-inputs/manifest.json \
  --inputs /tmp/minisgl-lc-pilot /tmp/minisgl-lc-r1 /tmp/minisgl-lc-main /tmp/minisgl-lc-accurate \
  --output /tmp/minisgl-lc-summary.json
```

同时输出同名 `.html`，或通过 `--html-output` 指定新路径。热图保留负收益、缺失格、逐repeat值及受控覆盖状态，
不把不同repeat或B两种策略混成一个均值。B机制比较仍属于B组，不新增C组。
TTFT使用计划到达到首token；首ITL、全部ITL、TPOT、E2E、窗口/排空吞吐、失败及部分输出沿用 P5 分母。

正覆盖必须 v2/REQUEST_ONLY且实际H等于目标H；0%预期准确回退。
查询截断、源失效/目录淘汰、错误路径、批次形状不符、未排空引用或Worker变化会标记
`CONTROLLED_COVERAGE_NOT_ACHIEVED`。失败或无收益仍保留，不据收益筛格。
r=1是内容/执行一致性门禁，不证明r<1任务质量；synthetic质量和性能验收始终 UNASSESSED。

每个suite保存 plan、冻结manifest、preflight、suite-report；每个job保存完整命令、服务/客户端日志，
并在 `run/` 保存 run/workload/warmup/manifest/samples/health/report。
run.json另保存相关实现文件SHA及Git HEAD/dirty，避免未提交工具只靠HEAD冒充同版本。
输出目录或汇总输出已存在会拒绝覆盖；不要只复制 report，也不要使用 `git add .` 收集实验数据。
异常仅取消本入口创建的进程组；清理失败会停止剩余任务，保留未运行任务清单。

## 本地验证范围

新增生成器、runner、汇总、计划及生命周期的 CPU 测试位于 `tests/core/test_length_coverage*.py`。
真实 SHM/TCP/HTTP/SSE 的 CPU 集成覆盖回退原因和复制字节透传，位于 `tests/integration/test_pd_recompute_system.py`。
完整回归使用 `CUDA_VISIBLE_DEVICES=''` 屏蔽GPU；这些结果均不是GPU性能或质量验证。
