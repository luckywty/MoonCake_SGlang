#!/usr/bin/env python3
"""Standalone FA2 packed-mask probe; no model, Mini-SGLang service, or pool.

The probe preserves fi.py's flattened token-slot (logical page_size=1) view.
CUDA/FlashInfer imports are delayed so --help also works on CPU hosts.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Callable


def query_positions(length: int, count: int) -> list[int]:
    """Choose sorted, non-contiguous original positions, including both ends."""
    if not 2 <= count < length:
        raise ValueError("require 2 <= query-count < seq-len")
    return [i * (length - 1) // (count - 1) for i in range(count)]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="Visible CUDA device index")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--query-count", type=int, default=96)
    parser.add_argument("--q-heads", type=int, default=32)
    parser.add_argument("--kv-heads", type=int, default=8)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--dtype", choices=("bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--iterations", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--atol", type=float, default=0.02)
    parser.add_argument("--rtol", type=float, default=0.02)
    parser.add_argument("--output", type=Path, required=True, help="New JSON report path")
    return parser


def _summary(samples: list[float]) -> dict:
    values = sorted(samples)
    return {
        "median_ms": statistics.median(values),
        "p95_ms": values[math.ceil(0.95 * len(values)) - 1],
        "min_ms": values[0],
        "samples": len(values),
    }


def _cuda_time(torch, operation: Callable, iterations: int, warmup: int) -> dict:
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    samples = []
    for _ in range(iterations):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        operation()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return _summary(samples)


def _wall_time(torch, operation: Callable, iterations: int) -> dict:
    samples = []
    for _ in range(iterations):
        torch.cuda.synchronize()
        started = time.perf_counter()
        operation()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - started) * 1000)
    return _summary(samples)


def _reference(torch, q, k, v, positions):
    """FP32 GQA math, using original Query positions rather than suffix alignment."""
    allowed = torch.arange(k.shape[0], device=q.device)[None, :] <= positions[:, None]
    groups = q.shape[1] // k.shape[1]
    output = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    # One head at a time bounds the reference's N*N FP32 workspace.
    for head in range(q.shape[1]):
        scores = q[:, head].float() @ k[:, head // groups].float().T
        scores *= q.shape[-1] ** -0.5
        scores.masked_fill_(~allowed, float("-inf"))
        output[:, head] = torch.softmax(scores, dim=-1) @ v[:, head // groups].float()
    return output


def _comparison(torch, actual, expected, atol: float, rtol: float) -> dict:
    diff = actual.float() - expected.float()
    finite = bool(torch.isfinite(actual).all()) and bool(torch.isfinite(expected).all())
    max_error = float(diff.abs().max())
    rmse = float(diff.square().mean().sqrt())
    return {
        "passed": finite
        and bool(torch.allclose(actual.float(), expected.float(), atol=atol, rtol=rtol)),
        "max_abs_error": max_error if math.isfinite(max_error) else None,
        "rmse": rmse if math.isfinite(rmse) else None,
        "finite": finite,
    }


def _json_finite(value):
    """Keep ERROR reports JSON-valid after nonfinite results or CLI numbers."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_finite(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_finite(item) for item in value]
    return value


def run_probe(args: argparse.Namespace, report: dict) -> None:
    import torch

    positions_list = query_positions(args.seq_len, args.query_count)
    if args.q_heads < 1 or args.kv_heads < 1 or args.q_heads % args.kv_heads:
        raise ValueError("q-heads must be a positive multiple of kv-heads")
    if args.head_dim < 1 or args.iterations < 1 or args.warmup < 1:
        raise ValueError("head-dim, iterations and warmup must be positive")
    if any(not math.isfinite(v) or v < 0 for v in (args.atol, args.rtol)):
        raise ValueError("tolerances must be finite and nonnegative")
    report["torch_version"] = torch.__version__
    report["torch_cuda_runtime"] = torch.version.cuda
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; no GPU validation was performed")
    torch.cuda.set_device(args.device)
    torch.backends.cuda.matmul.allow_tf32 = False
    device = torch.device("cuda", args.device)
    report["device"] = {
        "name": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "visible_index": args.device,
    }

    import flashinfer
    from flashinfer.quantization import packbits

    report["flashinfer_version"] = flashinfer.__version__
    report["query_positions"] = positions_list
    dtype = getattr(torch, args.dtype)
    torch.manual_seed(args.seed)
    with torch.inference_mode():
        q = torch.randn(args.seq_len, args.q_heads, args.head_dim, device=device, dtype=dtype)
        k = torch.randn(args.seq_len, args.kv_heads, args.head_dim, device=device, dtype=dtype)
        v = torch.randn_like(k)
        positions = torch.tensor(positions_list, device=device, dtype=torch.int64)
        sparse_q = q.index_select(0, positions)
        all_positions = torch.arange(args.seq_len, device=device)
        full_mask = all_positions[None, :] <= all_positions[:, None]
        sparse_mask = all_positions[None, :] <= positions[:, None]
        full_packed = packbits(full_mask.flatten(), bitorder="little")
        sparse_packed = packbits(sparse_mask.flatten(), bitorder="little")
        # batch_size=1: there is one flattened Q-major segment, padded to a byte
        # only at its end. No per-row padding and no inter-request padding.
        packing_checks = {}
        for name, mask, packed in (
            ("full", full_mask, full_packed), ("sparse", sparse_mask, sparse_packed)
        ):
            shifts = torch.arange(8, device=device, dtype=torch.uint8)
            unpacked = ((packed[:, None] >> shifts) & 1).flatten().bool()
            packing_checks[name] = bool(torch.equal(unpacked[: mask.numel()], mask.flatten()))
            packing_checks[name + "_zero_padding"] = not bool(unpacked[mask.numel() :].any())
        report["packing_checks"] = packing_checks

        workspace = torch.empty(128 * 1024**2, dtype=torch.uint8, device=device)
        kv_indptr = torch.tensor([0, args.seq_len], dtype=torch.int32, pin_memory=True)
        kv_indices = torch.arange(args.seq_len, dtype=torch.int32, device=device)
        last_page_len = torch.tensor([1], dtype=torch.int32, pin_memory=True)
        seq_lens = torch.tensor([args.seq_len], dtype=torch.int32, pin_memory=True)
        # Same view as fi.py: flatten physical pages into token-sized pages.
        cache = (k[:, None, :, :].contiguous(), v[:, None, :, :].contiguous())
        cases = {}
        for name, query, packed in (
            ("full_causal", q, None),
            ("full_packed", q, full_packed),
            ("sparse_packed", sparse_q, sparse_packed),
            ("sparse_causal_wrong_semantics", sparse_q, None),
        ):
            wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                workspace, kv_layout="NHD", backend="fa2"
            )
            qo_indptr = torch.tensor([0, len(query)], dtype=torch.int32, pin_memory=True)

            def plan(wrapper=wrapper, qo_indptr=qo_indptr, packed=packed):
                wrapper.plan(
                    qo_indptr=qo_indptr,
                    paged_kv_indptr=kv_indptr,
                    paged_kv_indices=kv_indices,
                    paged_kv_last_page_len=last_page_len,
                    num_qo_heads=args.q_heads,
                    num_kv_heads=args.kv_heads,
                    head_dim_qk=args.head_dim,
                    page_size=1,
                    packed_custom_mask=packed,
                    causal=packed is None,
                    pos_encoding_mode="NONE",
                    seq_lens=seq_lens,
                    q_data_type=dtype,
                    kv_data_type=dtype,
                    non_blocking=True,
                )

            plan()
            output = wrapper.run(q=query, paged_kv_cache=cache)
            torch.cuda.synchronize()
            cases[name] = (wrapper, query, packed, plan, output)

        full_ref = _reference(torch, q, k, v, all_positions)
        sparse_ref = _reference(torch, sparse_q, k, v, positions)
        report["correctness"] = {
            "full_causal_vs_math": _comparison(
                torch, cases["full_causal"][4], full_ref, args.atol, args.rtol
            ),
            "full_packed_vs_math": _comparison(
                torch, cases["full_packed"][4], full_ref, args.atol, args.rtol
            ),
            "sparse_packed_vs_original_positions": _comparison(
                torch, cases["sparse_packed"][4], sparse_ref, args.atol, args.rtol
            ),
            "sparse_packed_vs_full_causal_selected": _comparison(
                torch,
                cases["sparse_packed"][4],
                cases["full_causal"][4].index_select(0, positions),
                args.atol,
                args.rtol,
            ),
        }

        # A closed-form fixture proves that replacing original positions with
        # the default suffix-causal alignment is observably incorrect.
        zero_q = torch.zeros_like(sparse_q)
        zero_k = torch.zeros_like(k)
        ramp_v = (all_positions.float() / (args.seq_len - 1))[:, None, None]
        ramp_v = ramp_v.expand_as(v).to(dtype).contiguous()
        fixture_cache = (zero_k[:, None].contiguous(), ramp_v[:, None].contiguous())
        correct = cases["sparse_packed"][0].run(q=zero_q, paged_kv_cache=fixture_cache)
        wrong = cases["sparse_causal_wrong_semantics"][0].run(
            q=zero_q, paged_kv_cache=fixture_cache
        )
        fixture_ref = _reference(torch, zero_q, zero_k, ramp_v, positions)
        report["correctness"]["position_fixture"] = _comparison(
            torch, correct, fixture_ref, args.atol, args.rtol
        )
        difference = float((wrong.float() - fixture_ref).abs().max())
        report["negative_control"] = {
            "default_sparse_causal_max_abs_error": (
                difference if math.isfinite(difference) else None
            ),
            "passed": math.isfinite(difference) and difference > args.atol + args.rtol,
            "meaning": "Default causal sparse-Q is a deliberately incorrect numerical control.",
        }
        # Change only future V for the first selected Query; its output must
        # remain unchanged even though all later rows may legitimately change.
        changed_v = ramp_v.clone()
        changed_v[positions_list[0] + 1 :] += 10
        changed = cases["sparse_packed"][0].run(
            q=zero_q, paged_kv_cache=(fixture_cache[0], changed_v[:, None].contiguous())
        )
        report["correctness"]["no_future_value_leak"] = _comparison(
            torch, changed[0], correct[0], args.atol, args.rtol
        )

        report["timing"] = {}
        for name, (wrapper, query, packed, plan, _) in cases.items():
            def forward(wrapper=wrapper, query=query):
                return wrapper.run(q=query, paged_kv_cache=cache)

            run_timing = _cuda_time(torch, forward, args.iterations, args.warmup)
            plan_timing = _wall_time(torch, plan, args.iterations)

            def prepare_and_run(wrapper=wrapper, query=query, plan=plan):
                # plan() is synchronous on the host; synchronize in _wall_time
                # before reusing any pinned planner staging in the next sample.
                plan()
                wrapper.run(q=query, paged_kv_cache=cache)

            total_timing = _wall_time(torch, prepare_and_run, args.iterations)
            report["timing"][name] = {
                "run_cuda": run_timing,
                "plan_wall": plan_timing,
                "plan_plus_run_wall": total_timing,
                "query_rows": len(query),
                "numerically_valid": "wrong_semantics" not in name,
            }
        report["timing"]["sparse_mask_build_pack_wall"] = _wall_time(
            torch,
            lambda: packbits(
                (all_positions[None, :] <= positions[:, None]).flatten(), bitorder="little"
            ),
            args.iterations,
        )
        report["timing"]["full_mask_build_pack_wall"] = _wall_time(
            torch,
            lambda: packbits(
                (all_positions[None, :] <= all_positions[:, None]).flatten(), bitorder="little"
            ),
            args.iterations,
        )
        # Include actual mask construction+packing+planning+run in one sample.
        sparse_wrapper = cases["sparse_packed"][0]

        def sparse_end_to_end():
            packed = packbits(
                (all_positions[None, :] <= positions[:, None]).flatten(), bitorder="little"
            )
            sparse_wrapper.plan(
                qo_indptr=torch.tensor([0, len(sparse_q)], dtype=torch.int32, pin_memory=True),
                paged_kv_indptr=kv_indptr,
                paged_kv_indices=kv_indices,
                paged_kv_last_page_len=last_page_len,
                num_qo_heads=args.q_heads,
                num_kv_heads=args.kv_heads,
                head_dim_qk=args.head_dim,
                page_size=1,
                packed_custom_mask=packed,
                causal=False,
                pos_encoding_mode="NONE",
                seq_lens=seq_lens,
                q_data_type=dtype,
                kv_data_type=dtype,
                non_blocking=True,
            )
            return sparse_wrapper.run(q=sparse_q, paged_kv_cache=cache)

        report["timing"]["sparse_mask_plan_run_wall"] = _wall_time(
            torch, sparse_end_to_end, args.iterations
        )
        report["timing_notes"] = {
            "jit_and_warmup": (
                "Excluded from run timing; supported-kernel setup must succeed first."
            ),
            "scope": (
                "Single-layer attention only; excludes QKV/MLP, H2D, RoPE, top-k, "
                "model TTFT and P/D."
            ),
            "mask_layout": (
                "batch_size=1, Q-major flattened little-endian bits; "
                "only final segment byte padding."
            ),
            "comparison": (
                "sparse_causal_wrong_semantics is timing-only and is not an accurate "
                "algorithm baseline."
            ),
        }
        ok = all(packing_checks.values()) and all(
            v["passed"] for v in report["correctness"].values()
        )
        if not ok or not report["negative_control"]["passed"]:
            raise RuntimeError("Packed-mask correctness or negative-control check failed")
        report["status"] = "PASS"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.output.exists():
        print(f"Refusing to overwrite existing report: {args.output}", file=sys.stderr)
        return 2
    report = {
        "status": "ERROR",
        "schema_version": 1,
        "probe": "flashinfer_fa2_original_position_packed_mask",
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "model_loaded": False,
    }
    try:
        run_probe(args, report)
    except Exception as exc:
        report.update(status="ERROR", error_type=type(exc).__name__, error=str(exc))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(_json_finite(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print(f"{report['status']}: {args.output}")
    if "error" in report:
        print(report["error"], file=sys.stderr)
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
