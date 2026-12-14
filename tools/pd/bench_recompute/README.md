# 选择性重算基准入口

- P1 离线单卡：`make_workload.py`、`run_single_gpu.py`，说明见
  [P1 文档](../../../docs/pd/selective_kv_recompute_p1.md)。
- P5 系统 A/B：`make_system_workload.py`、`system_server.py`、`run_system.py`、`system_report.py`，
  完整命令、缓存隔离、质量策略和诊断口径见 [P5 文档](../../../docs/pd/selective_kv_recompute_p5.md)。

P5 输入要通过全源内容覆盖校验，不能直接把旧 P1 的 matches 当作在线命中指令。
每个正式 run 只测一种策略/负载/重复编号，默认要求新池和不同目标；r=1 单独运行。
无预声明策略时仅报告指标，状态为 UNASSESSED。CPU 测试与 GPU 系统实测分开记录。

- 长度 × 素材覆盖率：`make_length_coverage_workload.py`、`run_length_coverage.py`、
  `report_length_coverage.py`。默认只生成运行计划，显式 `--execute` 才启动服务；
  冻结输入、held-out warmup、B准确机制对照、原始门禁与完整归档见
  [工具说明](../../../docs/pd/length_coverage_tools.md)。

- B0/B1/B2 补测使用 [run_matrix.sh](run_matrix.sh) 启动 [run_matrix.py](run_matrix.py)，
  预先检查 Worker 所需的 ninja。入口按原计划复核 45 次历史运行，
  只安排 12 次 r=1 校验、27 次 B0 和 36 次 B2。预检、分段执行、续跑和报告见
  [1K–4K 实验说明](../../../docs/pd/recompute_matrix.md)。
