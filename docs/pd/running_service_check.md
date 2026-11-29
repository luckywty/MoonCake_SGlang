# 已运行 P/D 服务的联合验收

`tools/pd/check_running_pd.py` 连接已运行的单机 1P/1D `shm_dram + shared_shm` 服务。
适用于模型冒烟请求已成功后，继续核验历史 KV、并发稳定性和预热后的 token 延迟。
脚本使用独立请求前缀，不重启服务、不清空 GPU 或历史池，也不创建新的 CUDA 上下文。
运行期间保持窗口1的服务运行，暂停其他压测和手工生成请求，避免计数被其他客户端干扰。

## 服务器运行

在窗口2进入项目目录，更新脚本并运行。此次新增文件不改变已有服务代码，已运行的服务可继续使用。
默认 P/D 控制端口为 1919/1921，网关为 1940。

```bash
cd /root/MoonCake_SGlang
git pull --ff-only https://github.com/luckywty/MoonCake_SGlang.git main
source /root/.venv/bin/activate
export PATH="/root/.venv/bin:/usr/local/cuda/bin:$PATH"

PYTHONPATH=python PYTHONDONTWRITEBYTECODE=1 /root/.venv/bin/python \
  tools/pd/check_running_pd.py \
  --model /root/fshare/models/Qwen/Qwen3-8B \
  --input-tokens 256 --output-tokens 64 \
  --requests 8 --concurrency 1 4
```

输出目录自动生成在 `/tmp/minisgl-running-pd-*`，启动时打印准确路径。
`--output-dir` 可指定一个尚不存在的新目录，已有报告不会被覆盖。

## 验收内容

1. 检查 P/D 的角色、模型布局、主中转池、历史池身份以及预期 NUMA 清单；D GPU Radix 须关闭。
2. 向网关发送一个非流式 HTTP 请求，核对实际模型路径、输出 token 数及结束原因。
3. 使用唯一前缀生成一轮 token，等待请求、写入和 reader 排空；检查 D 新计算的完整页已经发布 READY。
4. 下一轮输入直接拼接上一轮的原始 token ID，包含 D 生成内容。要求 P 的成功共享恢复计数、
   `restored_tokens` 增加且没有恢复 fallback；再次重放核对 greedy 输出。最后一个采样 token
   尚无 KV，脚本不会把它算作已缓存的完整页。
5. 并发 1 和 4 分别预热、再发测量请求；busy、超时、断连和 token 数错误均计为失败，不自动重试。
6. 核对 Worker 未重启、请求行归还、无 protected token、无在途历史 reader、STAGED 或隔离页，
   无新 copy failure/fallback。P 的可淘汰 GPU 前缀会保留，不要求 GPU 空闲页数恢复为初值。
7. 排空后只读各共享段的槽位头，分别报告配置节点与实际有 READY 页的节点。

历史池写入是可选缓存操作；若生成页被跳过或未形成完整连续前缀，该阶段报失败并保留证据，
不会仅因请求更快就宣称 DRAM 命中。greedy 重放检查也不能替代独立 Unified 的数值对照。

## 测量口径

- 计时从调用 `PDClient.stream()` 前开始，覆盖客户端准入、连接、D reserve、P Prefill 和传输。
- TTFT 是第一个真实 token ID 的到达时间；TPOT 对每个成功请求使用
  `(最后 token 时间 - 首 token 时间) / (实际输出 token 数 - 1)`。
- 另存首 token 到第二个 token 的间隔，以及端到端请求完成时间。
- 这是直接 P/D 客户端口径，不包含网关 HTTP、分词和 Router 开销；HTTP 检查仅报告整请求耗时。
  没有通过 SSE 文本片段数或重新分词来推断 token 数。
- 延迟 P50/P95 从成功请求计算，同时单独报告全部请求的失败率。
  token/s 和 requests/s 只计成功请求，分母为整批墙钟时间；warmup 不进入测量汇总。
- 默认每档只有 8 个样本，属于联合验收和小规模观测，不作为正式性能结论。

## NUMA 结果

配置八个节点不代表小负载必须在每个节点都保存历史页。默认只在实际所有节点均有 READY 页时
给出 NUMA `PASS`，覆盖不足显示 `PARTIAL`，不会因此单独把整体验收判为失败。
如需强制覆盖全部节点，可增加请求数并启用严格检查：

```bash
PYTHONPATH=python /root/.venv/bin/python tools/pd/check_running_pd.py \
  --model /root/fshare/models/Qwen/Qwen3-8B \
  --requests 24 --concurrency 1 4 --require-all-numa-used
```

较小 KV 页的模型或较大历史池可能需要更多流量才能触发跨节点溢出。槽位头观察是排空后的
逻辑占用快照，不是原子目录快照，也没有重新测量所有物理页驻留；真实八节点驻留和 CUDA
双进程注册仍使用 [NUMA 预检](numa_container_preflight.md)。

## 结果文件

- `report.md`：各阶段结果、并发档位的延迟和吞吐摘要。
- `summary.json`：服务身份、阶段证据、缓存计数、每节点占用及前后 health。
- `requests.jsonl`：所有直接请求，包括 warmup 和失败请求的 token ID、逐 token 时间、错误。
- `error.log`：仅在异常中止时生成，保留具体栈信息。

退出码 0 表示要求的检查通过；退出码 1 表示失败或中断。失败也会保留已收集的报告。

## 本地验证边界

新增 24 项 CPU 测试覆盖逐 token 计时、失败分母、超时与部分输出、服务身份、真实恢复计数
判据、只读 NUMA 槽位观察、HTTP 503 错误保留，以及模拟传输下完整执行流程和严格 NUMA 检查。
本地实际执行为 **24 passed**；Ruff、Black 和 `--help` 检查通过。
这些测试不加载模型、不执行 CUDA，真实验收结果由服务器运行脚本生成。

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=python .venv/bin/python -m pytest \
  tests/misc/test_running_pd_checker.py \
  -q -o addopts='' -p no:cacheprovider --tb=short
```
