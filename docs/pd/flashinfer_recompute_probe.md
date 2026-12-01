# FlashInfer FA2 原位置因果遮罩 GPU 探针

该 P0 探针独立验证服务器实际安装的 FlashInfer 是否支持选择性重计算所需的
`packed_custom_mask`。它不启动 Mini-SGLang 服务、不读模型权重、不创建共享池，
不修改线上 Attention、目录或协议。CPU 主机可查看 `--help`，CUDA 不可用会输出
ERROR 并非零退出，不能报告 GPU PASS。

## 运行

在远端仓库根目录、现有 GPU 虚拟环境中运行：

```bash
python tools/pd/probe_flashinfer_recompute_mask.py \
  --device 0 --seq-len 512 --query-count 96 \
  --iterations 50 --warmup 10 \
  --output /tmp/minisgl-fa2-mask-512.json
```

用非 8 倍数长度补查 packed bit 尾部填充：

```bash
python tools/pd/probe_flashinfer_recompute_mask.py \
  --device 0 --seq-len 513 --query-count 97 \
  --output /tmp/minisgl-fa2-mask-513.json
```

已有报告不覆盖；重复运行须换输出文件。默认 BF16、32 个 Q heads、8 个 KV heads、
head_dim=128，与当前 Qwen3-8B 的 GQA 几何一致。512-token 只用于轻量可行性验证，
可另行提高 `--seq-len` 和 `--query-count` 测量长上下文；参考计算也会随长度增长。

## 检查范围

使用当前 `attention/fi.py` 的 `BatchPrefillWithPagedKVCacheWrapper`、`kv_layout="NHD"`、
`backend="fa2"`、逻辑 `page_size=1` 和 token slot 索引。该逻辑视图不改变项目物理
16-token 页的定义。全局模型 `Batch` 或 `Context` 不参与探针。

Query 从原序列选取排序后的非连续位置，包含首尾。正确 mask 按原位置生成：
`allowed(p,j) = (j <= p)`。mask 按 Q-major 展平，由 FlashInfer `packbits(..., bitorder="little")`
打包。探针为单请求 batch，只有整个请求末尾补齐字节，没有逐行 padding。

数值检查包括：

- 全量 Query 的默认 causal、全量 Query 的 packed mask，分别对照独立 FP32 数学 Attention。
- 稀疏 Query 的 packed mask，对照原位置 FP32 参考及全量默认 causal 输出的对应行。
- 零 Q/K、位置递增 V 的确定性反例：默认 sparse causal 使用后缀对齐，会与原位置结果产生
  可检测差异；packed mask 必须仍与参考对齐。
- 只修改首个 Query 的未来 V，其输出必须不变，检测未来信息泄漏。
- little-endian 解包还原和末字节 padding 检查。

默认容差为 `atol=0.02, rtol=0.02`，报告每项最大绝对误差、RMSE 和 finite 状态。
可通过参数覆盖，但报告保留实际阈值；不要仅为使失败通过而放宽容差。
非有限数值仍产生 ERROR 报告，相应统计以 JSON `null` 表示，不丢失失败证据。

## 性能读数

每种 case 同时记录预热后的 CUDA Event `run_cuda`、同步后的 CPU `plan_wall`、
`plan_plus_run_wall`。另外记录 mask 生成与打包，以及实际 mask 生成、打包、plan、run
组合的 `sparse_mask_plan_run_wall`，以便看到 kernel 加速是否被准备开销抵消。

`sparse_causal_wrong_semantics` 使用与 sparse packed 相同的 Q 数量，但数值语义错误，
仅帮助诊断自定义遮罩的额外 kernel 成本，不能作为准确算法的性能基线。有效的缩减计算对照
为 sparse packed 与 full causal；完整净收益还要看 mask/plan 的实际成本。

这些读数不包含 QKV、MLP、素材 H2D、re-RoPE、top-k、完整模型采样或 P/D 通信，
不是 Qwen3-8B TTFT 净收益。JIT/初始化不计入预热后的 kernel 时间。

## 判定与阶段门禁

只有所有数值、packing、未来泄漏及反例有效性检查都通过，脚本才以退出码 0 输出 PASS。
API 不支持、kernel 编译/执行失败、CUDA 不可用或数值不通过均输出 ERROR，退出码 1；
已有报告拒绝覆盖退出码 2。JSON 记录设备名称、compute capability、Torch/CUDA/FlashInfer
版本、随机种子和所有参数。若设备不是目标 4090，该报告不能作为 4090 实测证据。

P0 探针 PASS 只证明该环境的单层 mask 路径可用。用户确认探针结果后才进入 P1。
P1 还必须在远端 4090 上完成单卡 Qwen3-8B 质量和模型 TTFT 净收益微基准；用户确认
P1 达标后才允许 P2/P3。探针的较快 kernel 或 CPU 测试通过都不能替代该硬门禁。

API 依据：[Paged Prefill plan](https://docs.flashinfer.ai/api/attention.html#flashinfer.prefill.BatchPrefillWithPagedKVCacheWrapper.plan)、
[packbits](https://docs.flashinfer.ai/generated/flashinfer.quantization.packbits.html)。
实际支持情况由本次服务器运行决定，不由在线文档版本推断。
