"""Summarize successful-request latency, all-attempt failures, and windowed token rates."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

from common import dump_json


def percentile(values, q):
    values = sorted(v for v in values if v is not None and math.isfinite(v))
    if not values:
        return None
    pos = (len(values) - 1) * q
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


def summarize(records, phase):
    successful = [r for r in records if r["ok"]]
    elapsed = phase["elapsed_s"]
    result = {
        "attempted": len(records),
        "successful": len(successful),
        "failed": len(records) - len(successful),
        "failure_rate": (len(records) - len(successful)) / len(records) if records else None,
        "elapsed_s": elapsed,
        "req_per_s": len(successful) / elapsed if elapsed else None,
        "output_tok_per_s": sum(r["output_tokens"] for r in successful) / elapsed
        if elapsed
        else None,
        "errors": dict(Counter(r.get("error_type", "unknown") for r in records if not r["ok"])),
    }
    for name in ("ttft", "tpot", "e2e"):
        for label, q in (("p50", 0.50), ("p95", 0.95), ("p99", 0.99)):
            value = percentile([r[name] for r in successful], q)
            result[f"{name}_{label}_ms"] = value * 1000 if value is not None else None
    for name in (
        "t_p_prefill",
        "t_p_d2h_commit",
        "t_proxy_d_queue",
        "t_d_h2d_install",
        "t_d_step2",
    ):
        values = [r[name] for r in records if name in r]
        result[name + "_samples"] = len(values)
        for label, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99)):
            value = percentile(values, q)
            result[f"{name}_{label}_ms"] = value * 1000 if value is not None else None
    gaps = [gap for r in successful for gap in r["itl_list"]]
    result["itl_max_ms"] = 1000 * max(gaps) if gaps else None
    result["client_lag_p95_ms"] = 1000 * (
        percentile([r.get("client_lag_s", 0) for r in records], 0.95) or 0
    )
    start, end = phase.get("window_start_s"), phase.get("window_end_s")
    if start is not None:
        token_count = sum(sum(start <= t < end for t in r["token_times_s"]) for r in successful)
        result["window_output_tok_per_s"] = token_count / (end - start)
        per_request, window_gaps = [], []
        for record in successful:
            times = record["token_times_s"]
            selected = [b - a for a, b in zip(times, times[1:]) if b >= start and a < end]
            if selected:
                per_request.append(sum(selected) / len(selected))
                window_gaps.extend(selected)
        for label, q in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99)):
            value = percentile(per_request, q)
            result[f"window_tpot_{label}_ms"] = value * 1000 if value is not None else None
        result["window_itl_max_ms"] = 1000 * max(window_gaps) if window_gaps else None
    return result


def cache_delta(phase, records):
    before, after = phase.get("before", {}).get("workers"), phase.get("after", {}).get("workers")
    if not before or not after:
        return {"dram_lookup_hit_rate": None}
    if [w["instance_id"] for w in before] != [w["instance_id"] for w in after]:
        raise ValueError("Workers restarted within a measured phase")
    keys = (
        "restored_tokens",
        "offloaded_tokens",
        "local_hit_tokens",
        "remote_hit_tokens",
        "skipped_pages",
        "copy_failed_pages",
        "pull_fallbacks",
    )
    result = {
        f"{role}_{key}": b.get("dram_cache", {}).get(key, 0) - a.get("dram_cache", {}).get(key, 0)
        for role, a, b in zip(("p", "d"), before, after)
        for key in keys
    }
    denominator = sum(r["input_tokens"] for r in records)
    result["p_dram_restore_input_fraction"] = (
        result["p_restored_tokens"] / denominator if denominator else None
    )
    result["dram_lookup_hit_rate"] = (
        None  # Workers expose restores, not an eligible-lookup denominator.
    )
    for key in ("evictions", "full", "allocations", "duplicates", "commits", "aborts"):
        result["directory_" + key] = phase["after"].get("directory", {}).get(key, 0) - phase[
            "before"
        ].get("directory", {}).get(key, 0)
    return result


def collect(root):
    rows, cache = [], []
    for group in ("a", "b"):
        for experiment in ("e1", "e2"):
            directory = root / group / experiment
            if (
                not (directory / "requests.jsonl").exists()
                or not (directory / "phases.json").exists()
            ):
                continue
            records = [
                json.loads(line)
                for line in (directory / "requests.jsonl").read_text().splitlines()
                if line.strip()
            ]
            phases = json.loads((directory / "phases.json").read_text())
            for phase in phases:
                if phase["phase"] != "measure":
                    continue
                selected = [
                    r for r in records if r["phase"] == "measure" and r["level"] == phase["level"]
                ]
                cache.append(
                    {
                        "group": group,
                        "experiment": experiment,
                        "level": phase["level"],
                        **cache_delta(phase, selected),
                    }
                )
                cohorts = ("all",) if experiment == "e1" else ("background", "burst", "all")
                for cohort in cohorts:
                    subset = (
                        selected
                        if cohort == "all"
                        else [r for r in selected if r["cohort"] == cohort]
                    )
                    rows.append(
                        {
                            "group": group,
                            "experiment": experiment,
                            "level": phase["level"],
                            "cohort": cohort,
                            "background_broken": phase.get("background_broken", 0),
                            **summarize(subset, phase),
                        }
                    )
    baselines = {
        r["group"]: r
        for r in rows
        if r["experiment"] == "e2" and r["cohort"] == "background" and float(r["level"]) == 0
    }
    for row in rows:
        if row["experiment"] == "e2" and row["cohort"] == "background":
            base = baselines.get(row["group"], {}).get("window_tpot_p95_ms")
            value = row.get("window_tpot_p95_ms")
            row["no_burst_window_tpot_p95_ms"] = base
            row["window_tpot_p95_vs_no_burst"] = (
                value / base if value is not None and base else None
            )
    return rows, cache


def write_report(root):
    root = Path(root)
    rows, cache = collect(root)
    dump_json(root / "metrics.json", {"metrics": rows, "cache_deltas": cache})
    fields = list(dict.fromkeys(key for row in rows for key in row if key != "errors"))
    with (root / "metrics.csv").open("w", newline="") as output:
        writer = csv.DictWriter(
            output, fieldnames=fields or ["group", "experiment"], extrasaction="ignore"
        )
        writer.writeheader()
        writer.writerows(rows)
    cache_fields = list(dict.fromkeys(key for row in cache for key in row))
    with (root / "cache.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=cache_fields or ["group", "experiment"])
        writer.writeheader()
        writer.writerows(cache)
    manifest = json.loads((root / "run.json").read_text()) if (root / "run.json").exists() else {}
    gate_path = root / "e0/consistency.json"
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else {"status": "NOT_RUN"}
    lines = [
        "# Mini-SGLang A/B 实验",
        "",
        f"运行状态：{manifest.get('status', 'UNKNOWN')}；E0 token 门禁：{gate['status']}。",
        f"Smoke：{manifest.get('config', {}).get('smoke', 'unknown')}。仅有 A/B 两组；原始指标见 metrics.csv。",
        "",
        f"A：官方 9a91cfaf，2×TP=1 Unified，eager；B：1P1D，{manifest.get('config', {}).get('b_transfer_mode', 'shm_dram')} + shared_shm，D Radix 开启，cache_aware/balanced。",
        "",
        "延迟分位数只用成功请求，失败始终留在分母且不重试。小样本 P95/P99 仅供观察；后台流和突发流分别统计。",
        "",
        "| 实验/档位/流 | 组 | 成功/总数 | TTFT P50/P95/P99 ms | TPOT P50/P95/P99 ms | ITL max ms | E2E P50/P95 ms | req/s | 输出 tok/s | 窗口输出 tok/s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    if manifest.get("model_profile"):
        geometry = manifest.get("geometry", {})
        kv_bytes = geometry.get("bytes_per_token")
        kv_label = f"{kv_bytes / 1024:.2f} KiB/token" if kv_bytes is not None else "unknown"
        model_path = manifest.get("config", {}).get("model_path", "unknown")
        block_pages = manifest.get("config", {}).get("pd_dram_batch_pages", "unknown")
        lines.insert(
            4,
            f"模型参数档位：{manifest['model_profile']}；模型目录：{model_path}；实际 BF16 KV：{kv_label}；内部复制块：{block_pages} 页。",
        )

    def number(value):
        return "n/a" if value is None else f"{value:.2f}"

    def quantiles(row, name, labels=("p50", "p95", "p99")):
        return "/".join(number(row.get(f"{name}_{label}_ms")) for label in labels)

    for row in sorted(
        rows, key=lambda r: (r["experiment"], float(r["level"]), r["cohort"], r["group"])
    ):
        lines.append(
            f"| {row['experiment']}/{row['level']}/{row['cohort']} | {row['group'].upper()} | {row['successful']}/{row['attempted']} | "
            f"{quantiles(row, 'ttft')} | {quantiles(row, 'tpot')} | {number(row['itl_max_ms'])} | "
            f"{quantiles(row, 'e2e', ('p50', 'p95'))} | {number(row['req_per_s'])} | {number(row['output_tok_per_s'])} | {number(row.get('window_output_tok_per_s'))} |"
        )
    lines += [
        "",
        "吞吐分母为整批墙钟时间（E2 含背景建立和排空）；窗口输出 tok/s 只计固定注入窗口内成功请求的真实 token。",
        "E2 的窗口 TPOT/ITL 另存 CSV（window_*）：按与窗口相交的 token 间隔计算，可检查整请求 TPOT 是否稀释尖刺。",
        "Poisson TTFT/E2E 从计划到达时刻计时，client_lag_p95_ms 单独保留。",
        "",
        "| B 缓存阶段 | P 恢复 tokens | D 恢复 tokens | P 恢复/input 比例 | P/D skipped pages | 目录 evictions/full |",
        "|---|---|---|---|---|---|",
    ]
    for row in cache:
        if row["group"] == "b":
            lines.append(
                f"| {row['experiment']}/{row['level']} | {row.get('p_restored_tokens', 'n/a')} | {row.get('d_restored_tokens', 'n/a')} | "
                f"{number(row.get('p_dram_restore_input_fraction'))} | {row.get('p_skipped_pages', 'n/a')}/{row.get('d_skipped_pages', 'n/a')} | "
                f"{row.get('directory_evictions', 'n/a')}/{row.get('directory_full', 'n/a')} |"
            )
    lines += [
        "",
        "| E2 背景流注入窗口 | 组 | TPOT P50/P95/P99 ms | ITL max ms | 中断流数 |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        if row["experiment"] == "e2" and row["cohort"] == "background":
            lines.append(
                f"| {row['level']} QPS | {row['group'].upper()} | {quantiles(row, 'window_tpot')} | "
                f"{number(row.get('window_itl_max_ms'))} | {row['background_broken']} |"
            )
    lines += [
        "",
        "| 交接阶段（P50/P95 ms；仅已完成阶段） | 实验/档位/流 | P Prefill | P D2H+commit | 代理 D 排队 | D H2D 安装 | D 第 2 token |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        if row.get("t_p_prefill_samples", 0):
            timing_names = (
                "t_p_prefill",
                "t_p_d2h_commit",
                "t_proxy_d_queue",
                "t_d_h2d_install",
                "t_d_step2",
            )
            lines.append(
                f"| {row['group'].upper()} | {row['experiment']}/{row['level']}/{row['cohort']} | "
                + " | ".join(quantiles(row, n, ("p50", "p95")) for n in timing_names)
                + " |"
            )
    lines += [
        "",
        "恢复/input 比例不是目录查询命中率：服务未暴露合适的查询分母，dram_lookup_hit_rate 保留为 null。完整前后 health、淘汰和失败证据保存在 phases.json。",
        "本实验评估整套 A/B 系统；B 同时启用 D HBM Radix 与共享历史缓存，不能把全部差异归因于 DRAM。",
        f"E1 高并发可能超过单 D 的 {manifest.get('config', {}).get('e1_hbm_gib', 5)} GiB KV 预算；结合失败率、代理排队时间解释容量压力。",
    ]
    controlled = [r for r in rows if r.get("window_tpot_p95_vs_no_burst") is not None]
    if controlled:
        lines += [
            "",
            "| E2 背景流 | 组 | 窗口 TPOT P95 ms | 本组 0 QPS 基线 ms | 相对基线倍率 |",
            "|---|---|---|---|---|",
        ]
        for row in controlled:
            lines.append(
                f"| {row['level']} QPS | {row['group'].upper()} | {number(row['window_tpot_p95_ms'])} | "
                f"{number(row['no_burst_window_tpot_p95_ms'])} | {number(row['window_tpot_p95_vs_no_burst'])} |"
            )
    for row in rows:
        if row["errors"]:
            lines += [
                "",
                f"{row['group']}/{row['experiment']}/{row['level']}/{row['cohort']} 错误：`{json.dumps(row['errors'])}`",
            ]
    (root / "report.md").write_text("\n".join(lines) + "\n")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    write_report(args.output_dir)
    print(args.output_dir / "report.md")


if __name__ == "__main__":
    main()
