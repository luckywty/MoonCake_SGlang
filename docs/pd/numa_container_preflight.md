# 受限 CPU 集合下的 NUMA 验收

适用于宿主机暴露多个 NUMA 内存节点，但容器仅获准使用部分 CPU 的单机实验。
下面使用已探测的两张 GPU：GPU 0 位于节点 3，GPU 1 位于节点 4；
CPU 集合为 `5-7,32-42`，内存节点允许 `0-7`。运行前应确认租机分配仍一致。

| 用途 | CPU 位置 | GPU/内存位置 |
|---|---|---|
| P Worker | 节点 0，CPU 5–7 | GPU 0，真实节点 3；默认 Host 分配策略也为节点 3 |
| D Worker | 节点 4，CPU 32–39 | GPU 1，真实节点 4；默认 Host 分配策略也为节点 4 |
| 主中转池 | 初始化可借用获准 CPU | 仅节点 3、4 |
| 共享历史池 | 初始化可借用获准 CPU | 节点 0–7，每节点独立段 |

CPU 节点与 GPU/共享内存亲和节点分别配置。无需把 GPU 0 的拓扑改成节点 0。
初始化会先设置目标内存策略，再 `mbind → first-touch → 实际驻留核验`。
内存策略、驻留或 CUDA 注册失败均报错；没有改变 KV 页格式或共享目录分配规则。

## 先运行小容量共享池预检

将修改后的同一份代码同步至服务器 `/root/MoonCake_SGlang` 后执行。
下面的 `env -u MINISGL_GPU_NUMA_MAP` 只为本条命令移除测试用 GPU 映射，使用真实 sysfs 拓扑。
测试会临时创建共享段，退出时清理；无需先加载模型。

主中转池，两个节点，默认每个槽位 4 MiB：

```bash
cd /root/MoonCake_SGlang
env -u MINISGL_GPU_NUMA_MAP \
  PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 /root/.venv/bin/python \
  tools/pd/verify_shm_dram.py \
  --prefill-gpu 0 --decode-gpu 1 \
  --prefill-cpu-numa-node 0 --decode-cpu-numa-node 4 \
  --numa-nodes 3,4 --iterations 10 --timeout 120
```

共享历史池，八个节点，默认每节点一个约 2 MiB 的全层 KV 页，合计约 16 MiB：

```bash
env -u MINISGL_GPU_NUMA_MAP \
  PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 /root/.venv/bin/python \
  tools/pd/verify_shared_dram_history.py \
  --prefill-gpu 0 --decode-gpu 1 \
  --prefill-cpu-numa-node 0 --decode-cpu-numa-node 4 \
  --numa-nodes 0,1,2,3,4,5,6,7 --iterations 10 --timeout 120
```

检查程序正常退出，输出 `numa_residency_verified: true`，每个 GPU 进程同时注册了全部段：
中转池各 2 段，历史池各 8 段。注册记录还应显示 GPU 节点 3/4、CPU 节点 0/4 和实际 CPU 集合。
每个节点应分别有 D2H、H2D 结果；历史池每次恢复须输出 `correct: true`。
实际驻留由初始化进程核验，不能用 manifest 中的节点编号代替这一检查。

这些预检覆盖真实共享段、双进程 CUDA 注册、DMA 和历史页恢复，仍不等于模型性能验收。
普通 `torch.pin_memory()` 或单页 NUMA 探针通过，也不能代替它们。

## 再启动小预算模型冒烟

替换为公共目录中实际存在、单卡可容纳且符合当前 TP=1/MHA 限制的模型路径。
历史池先使用 **1 GiB 主机总预算**，默认每节点约 128 MiB。

```bash
env -u MINISGL_GPU_NUMA_MAP \
  PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 /root/.venv/bin/python \
  -m minisgl.disagg.launcher \
  --model /root/fshare/models/REPLACE_WITH_ACTUAL_MODEL --model-source huggingface \
  --dtype bfloat16 \
  --num-prefill-workers 1 --num-decode-workers 1 \
  --prefill-gpus 0 --decode-gpus 1 \
  --prefill-cpu-numa-nodes 0 --decode-cpu-numa-nodes 4 \
  --pd-transfer-backend shm_dram --pd-shm-numa-nodes 3,4 \
  --pd-dram-cache-mode shared_shm \
  --pd-shared-dram-numa-nodes 0,1,2,3,4,5,6,7 \
  --pd-dram-cache-bytes 1073741824 \
  --pd-max-transfer-bytes 67108864 --pd-max-registered-bytes 2147483648 \
  --pd-layers-per-chunk 1 --pd-staging-slots 3 \
  --page-size 16 --max-seq-len-override 4096 --max-running-requests 4
```

此命令保留默认关闭的 D GPU Radix，适合先检查完整请求、跨请求历史复用和正常退出清理。
容量扩大、GPU 淘汰后的历史命中、多轮生成内容复用以及 TTFT/TPOT 测量放在功能验收之后。
八个内存节点共享容器的 112 GiB 上限，主中转池、历史池和其他 Host 内存合计计入该上限；
每个 Worker 的注册预算需覆盖历史池与主通道共享段之和。

## 参数兼容性

- Worker 直接启动时使用 `--pd-cpu-numa-id`，省略时沿用 `--pd-numa-id` 的 CPU 位置。
- 启动器使用 `--prefill-cpu-numa-nodes` / `--decode-cpu-numa-nodes`，每 Worker 一个值。
- 旧 `--prefill-numa-nodes` / `--decode-numa-nodes` 仍会覆盖亲和身份；本场景只需新增 CPU 参数。
- 历史池清单优先使用 `--pd-shared-dram-numa-nodes` 或 `MINISGL_SHARED_DRAM_NUMA_NODES`。
  未配置时保留旧清单规则。因此中转池显式选 3/4 时，应同时明确历史池八节点清单。
