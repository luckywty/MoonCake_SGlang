#!/usr/bin/env python3
"""Opt-in P1 Qwen3 single-GPU prototype: quality and full local TTFT, never serving."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time

# Direct script invocation and package imports use the same implementation.
REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "python") not in sys.path:
    sys.path.insert(0, str(REPO / "python"))

from tools.pd.bench_recompute.common import (  # noqa: E402
    assess_gate, finite_json, load_cases, load_policy, paired_summary, sha256_file,
)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--enable-recompute", action="store_true", help="Explicit offline opt-in")
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--workload", type=Path, required=True, help="Fixed raw-token JSONL")
    p.add_argument("--output-dir", type=Path, required=True,
                   help="New directory, never overwritten")
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--ratios", default="0.15,0.3")
    p.add_argument("--check-layer", type=int, default=1)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--iterations", type=int, default=10, help="Paired samples per round")
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--quality-tokens", type=int, default=16)
    p.add_argument("--quality-policy", type=Path,
                   help="Predeclared quality AND benefit policy JSON")
    p.add_argument("--exact-atol", type=float, default=0.05)
    p.add_argument("--exact-rtol", type=float, default=0.05)
    p.add_argument("--reserve-gib", type=float, default=2.0)
    p.add_argument("--seed", type=int, default=20261129)
    return p


def _save(path: Path, report):
    path.write_text(json.dumps(finite_json(report), ensure_ascii=False, indent=2,
                               allow_nan=False) + "\n")


def _material_digest(material):
    import torch

    digest = hashlib.sha256()
    for layer in material:
        for tensor in (layer.key, layer.value):
            digest.update(str((tuple(tensor.shape), str(tensor.dtype))).encode())
            digest.update(memoryview(tensor.contiguous().view(torch.uint8).numpy()))
    return digest.hexdigest()


def _trace(runtime, executor, initial, prompt, steps, forced=None):
    """Use the same continuation history for teacher forcing; no EOS shortening."""
    history, output, logits = list(prompt), [], []
    current = initial
    for i in range(steps):
        cpu = current.logits.detach().float().cpu()
        logits.append(cpu)
        token = int(cpu.argmax(-1).item()) if forced is None else forced[i]
        output.append(token)
        if i + 1 < steps:
            history.append(token)
            batch = runtime.make_batch(history, cached_len=len(history) - 1)
            current = executor.full_forward(batch)
    return output, logits


def _validate_args(args):
    if not args.enable_recompute:
        raise ValueError("P1 is disabled by default; pass --enable-recompute to opt in")
    if any(v < 1 for v in (args.rounds, args.iterations, args.warmup, args.quality_tokens)):
        raise ValueError("rounds, iterations, warmup and quality-tokens must be positive")
    if args.check_layer < 1 or args.device < 0:
        raise ValueError("check-layer must be >=1 and device must be nonnegative")
    if any(not math.isfinite(v) or v < 0 for v in (args.exact_atol, args.exact_rtol)):
        raise ValueError("exact tolerances must be finite and nonnegative")
    if not math.isfinite(args.reserve_gib) or args.reserve_gib < 1:
        raise ValueError("reserve-gib must be finite and >=1")
    ratios = [float(v) for v in args.ratios.split(",")]
    if not ratios or len(set(ratios)) != len(ratios) or any(
        not math.isfinite(v) or not 0 < v <= 1 for v in ratios
    ):
        raise ValueError("ratios must be distinct finite values in (0,1]")
    return ratios


def run(args, report):
    ratios = _validate_args(args)
    cases = load_cases(args.workload)
    policy = load_policy(args.quality_policy)
    if policy and set(policy["required_benefit_case_ids"]) - {c.case_id for c in cases}:
        raise ValueError("policy requires benefit cases absent from the workload")
    if any(len(c.teacher_token_ids) not in (0, args.quality_tokens)
           or len(c.expected_token_ids) > args.quality_tokens for c in cases):
        raise ValueError("teacher_token_ids must match quality-tokens; expected answer must fit")
    report.update(workload_sha256=sha256_file(args.workload), policy=policy,
                  policy_sha256=sha256_file(args.quality_policy) if args.quality_policy else None)
    _save(args.output_dir / "policy_before_run.json", policy)

    import torch
    from minisgl.recompute.config import RecomputeConfig
    from minisgl.recompute.executor import SelectiveRecomputeExecutor
    from minisgl.recompute.reference import build_plan
    from minisgl.recompute.runtime import FragmentMapping, OfflineRuntime
    from tools.pd.bench_recompute.metrics import compare_execution, teacher_metrics

    report.update(torch_version=torch.__version__, torch_cuda_runtime=torch.version.cuda)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; no P1 GPU/model validation performed")
    import flashinfer

    report["flashinfer_version"] = flashinfer.__version__
    torch.cuda.set_device(args.device)
    name = torch.cuda.get_device_name(args.device)
    report["device"] = {
        "name": name, "capability": list(torch.cuda.get_device_capability(args.device)),
        "total_memory_bytes": torch.cuda.get_device_properties(args.device).total_memory}
    if name != "NVIDIA GeForce RTX 4090":
        raise ValueError("this P1 hardware gate requires NVIDIA GeForce RTX 4090")
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    max_tokens = max(max(len(c.source_token_ids), len(c.input_token_ids)) for c in cases)
    if max_tokens > 8192:
        raise ValueError("P1 whole-prompt prototype supports prompts <=8192 tokens")
    with OfflineRuntime(
        str(args.model_path), max_tokens + args.quality_tokens,
        device_index=args.device, reserve_bytes=int(args.reserve_gib * 1024**3),
    ) as runtime:
        report["runtime"] = runtime.diagnostics
        report["model_loaded"] = True
        executor = SelectiveRecomputeExecutor(runtime.model, runtime.ctx, runtime.model_config)
        if args.check_layer >= runtime.model_config.num_layers:
            raise ValueError("check-layer is outside this model")
        for case in cases:
            report["current_case"] = case.case_id
            if any(v >= runtime.model_config.vocab_size for seq in
                   (case.source_token_ids, case.input_token_ids, case.teacher_token_ids,
                    case.expected_token_ids) for v in seq):
                raise ValueError(f"{case.case_id}: token outside model vocabulary")
            rng = random.Random(f"{args.seed}:{case.case_id}")
            config = RecomputeConfig(enabled=True, ratio=1.0, check_layer=args.check_layer)

            def request(ratio, *, capture=False):
                torch.cuda.synchronize(runtime.device)
                started = time.perf_counter()
                batch = runtime.make_batch(case.input_token_ids)
                prepared = time.perf_counter()
                restored = {}
                if ratio is None:
                    output = executor.full_forward(batch, capture_kv=capture)
                    forward_started = prepared
                    plan = None
                else:
                    # Candidate lookup is P2; rechecking the supplied raw-token matches
                    # and constructing the position plan are included in P1 TTFT.
                    for src, dst, length in case.matches:
                        if (case.source_token_ids[src:src + length]
                            != case.input_token_ids[dst:dst + length]):
                            raise ValueError("material token identity changed")
                    from dataclasses import replace
                    plan = build_plan(len(case.input_token_ids),
                                      [(dst, dst + length) for _, dst, length in case.matches],
                                      replace(config, ratio=ratio), runtime.model_config.num_layers)
                    prepared = time.perf_counter()
                    if plan.enabled:
                        restored = runtime.restore_material(material, [FragmentMapping(*m)
                                                                      for m in case.matches])
                        output_fn = lambda: executor.forward(batch, plan, capture_kv=capture)
                    else:
                        output_fn = lambda: executor.full_forward(batch, capture_kv=capture)
                    forward_started = time.perf_counter()
                    output = output_fn()
                first_token = int(output.logits.argmax(-1).to("cpu").item())
                ended = time.perf_counter()
                record = {"ttft_wall_ms": (ended - started) * 1000,
                          "prepare_wall_ms": (prepared - started) * 1000,
                          "restore_wall_ms": (forward_started - prepared) * 1000,
                          "forward_sample_wall_ms": (ended - forward_started) * 1000,
                          "first_token": first_token, "restore": restored,
                          "fallback_reason": plan.fallback_reason if plan else None,
                          "selected_count": output.selected_positions.numel(),
                          "cache_policy": output.cache_policy.value,
                          "diagnostics": output.diagnostics}
                return output, record

            with torch.inference_mode():
                fill_started = time.perf_counter()
                executor.full_forward(runtime.make_batch(case.source_token_ids))
                material = runtime.snapshot_kv(len(case.source_token_ids))
                fill_ms = (time.perf_counter() - fill_started) * 1000
                before = _material_digest(material)
                exact, _ = request(None, capture=True)
                all_selected, _ = request(1.0, capture=True)
                validation = compare_execution(
                    all_selected, exact, args.exact_atol, args.exact_rtol)
                if not validation["passed"]:
                    report["results"].append({"id": case.case_id, "exact_validation": validation})
                    raise RuntimeError(
                        f"{case.case_id}: r=1 per-layer KV/logits/greedy validation failed")
                del all_selected, exact
                # r=1 validation overwrote the private pool. Rebuild the exact
                # Prompt before any baseline continuation; old logits alone
                # cannot restore its corresponding KV state.
                exact, _ = request(None)
                base_greedy, base_trace = _trace(runtime, executor, exact, case.input_token_ids,
                                                args.quality_tokens)
                teacher = case.teacher_token_ids or tuple(base_greedy)
                if case.teacher_token_ids:
                    initial, _ = request(None)
                    _, base_trace = _trace(runtime, executor, initial, case.input_token_ids,
                                           args.quality_tokens, teacher)
                # No per-layer snapshots remain during performance sampling.
                del exact
                result = {"id": case.case_id, "purpose": case.purpose,
                          "prompt_tokens": len(case.input_token_ids),
                          "source_tokens": len(case.source_token_ids),
                          "material_tokens": sum(m[2] for m in case.matches),
                          "source_fill_and_snapshot_ms": fill_ms,
                          "source_fill_amortized": True, "material_sha256_before": before,
                          "exact_validation": validation, "teacher_token_ids": list(teacher),
                          "exact_greedy_ids": base_greedy, "variants": []}
                for ratio in ratios:
                    report["current_ratio"] = ratio
                    initial, _ = request(ratio)
                    _, approx_trace = _trace(runtime, executor, initial, case.input_token_ids,
                                             args.quality_tokens, teacher)
                    quality = teacher_metrics(approx_trace, base_trace)
                    initial, _ = request(ratio)
                    greedy, _ = _trace(runtime, executor, initial, case.input_token_ids,
                                       args.quality_tokens)
                    for _ in range(args.warmup):
                        request(None)
                        request(ratio)
                    pairs = []
                    for round_id in range(args.rounds):
                        for iteration in range(args.iterations):
                            order = ["exact", "selective"]
                            rng.shuffle(order)
                            samples = {}
                            for mode in order:
                                _, samples[mode] = request(None if mode == "exact" else ratio)
                            pair = {"case_id": case.case_id, "ratio": ratio, "round": round_id,
                                    "iteration": iteration, "order": order,
                                    "exact_ms": samples["exact"]["ttft_wall_ms"],
                                    "selective_ms": samples["selective"]["ttft_wall_ms"],
                                    "stages": samples}
                            pairs.append(pair)
                            report["complete_pairs"] = report.get("complete_pairs", 0) + 1
                            with (args.output_dir / "samples.jsonl").open("a") as f:
                                f.write(json.dumps(finite_json(pair), allow_nan=False) + "\n")
                    expected = case.expected_token_ids
                    result["variants"].append({"ratio": ratio, "teacher_forcing": quality,
                        "selective_greedy_ids": greedy,
                        "greedy_sequence_equal": greedy == base_greedy,
                        "task_exact_correct": (tuple(base_greedy[:len(expected)]) == expected)
                        if expected else None,
                        "task_selective_correct": (tuple(greedy[:len(expected)]) == expected)
                        if expected else None,
                        "performance": paired_summary(pairs, args.seed)})
                    if _material_digest(material) != before:
                        raise RuntimeError(f"{case.case_id}: source material was modified")
                result["material_unchanged"] = True
                report["results"].append(result)
                _save(args.output_dir / "report.json", report)
                del material, base_trace, approx_trace
        report["gate"] = assess_gate(report["results"], policy, name)
        report["peak_gpu_allocated_bytes"] = torch.cuda.max_memory_allocated(runtime.device)
        report["peak_gpu_reserved_bytes"] = torch.cuda.max_memory_reserved(runtime.device)
    report["status"] = "COMPLETE"  # Completion is not a quality/performance PASS.
    report.pop("current_case", None)
    report.pop("current_ratio", None)


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.output_dir.exists():
        print(f"Refusing to overwrite {args.output_dir}", file=sys.stderr)
        return 2
    args.output_dir.mkdir(parents=True)
    report = {"schema_version": 1, "status": "ERROR", "model_loaded": False, "results": [],
              "config": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "scope": ("offline TP1 BF16 eager, one private KV pool, "
                        "no serving/index/protocol/P-D"),
              "ttft_definition": ("CPU raw-token preparation start "
                                  "to greedy first token back on CPU"),
              "exclusions": ["amortized exact source prefill and D2H snapshot",
                             "P2 content index lookup",
                             "proxy/network", "final handoff D2H", "D admission/H2D/decode"],
              "promotion_authorized": False}
    try:
        report["git_head"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()
        paths = sorted((REPO / "python/minisgl/recompute").glob("*.py")) + sorted(
            Path(__file__).parent.glob("*.py"))
        report["code_sha256"] = {str(p.relative_to(REPO)): sha256_file(p) for p in paths}
        run(args, report)
    except BaseException as exc:
        report.update(status="ERROR", error_type=type(exc).__name__, error=str(exc))
        code = 130 if isinstance(exc, KeyboardInterrupt) else 1
    else:
        code = 0
    _save(args.output_dir / "report.json", report)
    print(f"{report['status']}: {args.output_dir / 'report.json'}")
    if report["status"] == "COMPLETE":
        print(f"P1 gate: {report['gate']['status']}; user confirmation still required for P2/P3")
    else:
        print(report.get("error", "P1 failed"), file=sys.stderr)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
