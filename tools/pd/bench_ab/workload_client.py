"""Deterministic token-ID workloads and asynchronous, real-token SSE measurements."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import math
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from uuid import uuid4

from common import PROTOCOL, dump_json, get_json, http_request, sse_data, token_digest


@dataclass
class LoadConfig:
    seed: int = 20261129
    prefix_count: int = 24
    prefix_tokens: int = 4096
    suffix_min: int = 256
    suffix_max: int = 512
    e1_output: int = 128
    e1_requests: int = 96
    e1_concurrency: tuple = (4, 8, 16)
    background_streams: int = 12
    background_input: int = 512
    background_output: int = 512
    background_ready_tokens: int = 2
    burst_min: int = 4096
    burst_max: int = 8192
    burst_output: int = 64
    e2_seconds: float = 60
    burst_qps: tuple = (0.5, 1.0, 2.0)
    gate_output: int = 16
    smoke: bool = False

    @classmethod
    def from_args(cls, args):
        from common import csv_values

        values = {"seed": args.seed, "smoke": args.smoke}
        if args.smoke:
            values.update(
                prefix_tokens=128,
                suffix_min=16,
                suffix_max=32,
                e1_output=8,
                e1_requests=24,
                e1_concurrency=(4,),
                background_streams=2,
                background_input=128,
                background_output=32,
                burst_min=256,
                burst_max=512,
                burst_output=8,
                e2_seconds=4,
                burst_qps=(1.0,),
                gate_output=8,
            )
        for name in ("e1_requests", "e2_seconds"):
            if getattr(args, name) is not None:
                values[name] = getattr(args, name)
        for name in ("prefix_count", "background_streams", "background_ready_tokens"):
            if getattr(args, name, None) is not None:
                values[name] = getattr(args, name)
        for name in ("e1_concurrency", "burst_qps"):
            if getattr(args, name) is not None:
                values[name] = tuple(
                    csv_values(getattr(args, name), int if name == "e1_concurrency" else float)
                )
        result = cls(**values)
        if (
            result.e1_requests < 1
            or result.prefix_count < 1
            or result.background_streams < 1
            or result.background_ready_tokens not in (1, 2)
            or result.background_output < result.background_ready_tokens
            or not math.isfinite(result.e2_seconds)
            or result.e2_seconds <= 0
            or not result.e1_concurrency
            or not result.burst_qps
        ):
            raise ValueError("Workload counts/duration/sweeps must be nonempty and positive")
        if (
            min(result.e1_concurrency) < 1
            or max(result.e1_concurrency) > result.e1_requests
            or min(result.burst_qps) < 0
            or any(not math.isfinite(q) for q in result.burst_qps)
            or len(set(result.e1_concurrency)) != len(result.e1_concurrency)
            or len(set(result.burst_qps)) != len(result.burst_qps)
        ):
            raise ValueError("Invalid concurrency or Poisson rates")
        return result


def add_load_arguments(parser):
    parser.add_argument("--prefix-count", type=int, help="Independent E1 prefixes; default=24")
    parser.add_argument(
        "--background-streams", type=int, help="E2 closed-loop lanes; full=12, smoke=2"
    )
    parser.add_argument(
        "--background-ready-tokens",
        type=int,
        choices=(1, 2),
        help="Token count required before burst injection; 2 proves D is decoding",
    )
    parser.add_argument(
        "--e1-requests", type=int, help="Measured requests per concurrency; full=96, smoke=24"
    )
    parser.add_argument("--e1-concurrency", help="CSV; full=4,8,16; smoke=4")
    parser.add_argument(
        "--e2-seconds", type=float, help="Poisson injection window per rate; full=60, smoke=4"
    )
    parser.add_argument(
        "--burst-qps", help="CSV; 0 enables the no-burst baseline; full=0.5,1,2; smoke=1"
    )


@dataclass
class Job:
    key: str
    ids: list
    count: int
    cohort: str = "all"
    metadata: dict = field(default_factory=dict)


class TokenFactory:
    def __init__(self, tokenizer, seed):
        self.seed = seed
        text = (
            "Inference systems manage memory pages, token sequences, queues and model attention. "
            "The experiment compares deterministic requests across independent GPU workers. "
            "Numbers observations measurements architecture scheduling reusable context. "
        )
        special = set(tokenizer.all_special_ids)
        self.pool = sorted(
            {int(i) for i in tokenizer.encode(text, add_special_tokens=False)} - special
        )
        if len(self.pool) < 16:
            raise ValueError("Tokenizer corpus has too few ordinary token IDs")

    def rng(self, label):
        seed = hashlib.sha256(f"{self.seed}/{label}".encode()).digest()
        return random.Random(int.from_bytes(seed[:16], "big"))

    def exact(self, label, length):
        if length < 1:
            raise ValueError("Token length must be positive")
        rng = self.rng(label)
        return [rng.choice(self.pool) for _ in range(length)]

    def prefixes(self, config):
        prefixes = [
            self.exact(f"e1/prefix/{i}", config.prefix_tokens) for i in range(config.prefix_count)
        ]
        if len({tuple(p[:16]) for p in prefixes}) != len(prefixes):
            raise ValueError("Independent prefixes accidentally share their first KV page")
        return prefixes

    def e1_jobs(self, config, label, count, prefixes=None):
        prefixes = prefixes if prefixes is not None else self.prefixes(config)
        rng = self.rng(f"e1/schedule/{label}")
        weights = [1.0 / (i + 1) for i in range(config.prefix_count)]  # Zipf(s=1.0).
        jobs = []
        for i in range(count):
            prefix = rng.choices(range(config.prefix_count), weights=weights, k=1)[0]
            length = rng.randint(config.suffix_min, config.suffix_max)
            suffix = self.exact(f"e1/{label}/suffix/{i}", length)
            jobs.append(
                Job(
                    f"{label}-{i}",
                    prefixes[prefix] + suffix,
                    config.e1_output,
                    metadata={
                        "prefix_id": prefix,
                        "prefix_tokens": config.prefix_tokens,
                        "suffix_tokens": length,
                    },
                )
            )
        return jobs

    def e2_bursts(self, config, qps):
        if not math.isfinite(qps) or qps < 0:
            raise ValueError("Poisson rate must be finite and nonnegative")
        if qps == 0:
            return []
        rng = self.rng(f"e2/poisson/{qps:g}")
        offset, result = rng.expovariate(qps), []
        while offset < config.e2_seconds:
            i = len(result)
            length = rng.randint(config.burst_min, config.burst_max)
            result.append(
                (
                    offset,
                    Job(
                        f"burst-{qps:g}-{i}",
                        self.exact(f"e2/{qps:g}/burst/{i}", length),
                        config.burst_output,
                        "burst",
                    ),
                )
            )
            offset += rng.expovariate(qps)
        return result

    def gate(self, config):
        short = [32 + i * 8 for i in range(10)]
        long = (
            [128 + (i % 3) * 64 for i in range(10)]
            if config.smoke
            else [1024 + (i % 4) * 1024 for i in range(10)]
        )
        return [
            Job(f"gate-{i:02}", self.exact(f"e0/{i}", length), config.gate_output)
            for i, length in enumerate(short + long)
        ]


def load_factory(model_path, seed):
    from transformers import AutoTokenizer

    return TokenFactory(
        AutoTokenizer.from_pretrained(
            str(model_path), local_files_only=True, trust_remote_code=False
        ),
        seed,
    )


async def measure(
    url,
    job,
    *,
    group,
    experiment,
    level,
    phase,
    origin,
    timeout=300,
    planned=None,
    on_first=None,
    on_token=None,
    transport=http_request,
):
    request_id = str(uuid4())
    payload = json.dumps(
        {
            "prompt_token_ids": job.ids,
            "max_tokens": job.count,
            "temperature": 0,
            "ignore_eos": True,
            "stream": True,
            "request_id": request_id,
        },
        separators=(",", ":"),
    ).encode()
    record = {
        "request_id": request_id,
        "job": job.key,
        "group": group,
        "experiment": experiment,
        "level": str(level),
        "phase": phase,
        "cohort": job.cohort,
        **job.metadata,
        "input_tokens": len(job.ids),
        "requested_output_tokens": job.count,
        "prompt_sha256": token_digest(job.ids),
        "token_ids": [],
        "token_times_s": [],
        "ok": False,
    }
    started = time.perf_counter()
    planned = started if planned is None else planned
    record.update(
        started_s=started - origin,
        scheduled_s=planned - origin,
        client_lag_s=max(0, started - planned),
    )

    async def collect():
        async with transport(
            url.rstrip("/") + "/v1/chat/completions",
            method="POST",
            body=payload,
            timeout=timeout,
            headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        ) as response:
            if response.status != 200:
                raise RuntimeError(
                    f"HTTP {response.status}: {(await response.body()).decode(errors='replace')[:2000]}"
                )
            done = False
            async for data in sse_data(response.chunks()):
                if data == "[DONE]":
                    done = True
                    break
                item = json.loads(data)
                if "error" in item:
                    raise RuntimeError(str(item["error"]))
                if "pd_timings" in item:
                    timing = item["pd_timings"]
                    allowed = {
                        "t_p_prefill",
                        "t_p_d2h_commit",
                        "t_proxy_d_queue",
                        "t_d_h2d_install",
                        "t_d_step2",
                    }
                    if (
                        not isinstance(timing, dict)
                        or set(timing) - allowed
                        or any(
                            type(v) not in (int, float) or not math.isfinite(v) or v < 0
                            for v in timing.values()
                        )
                    ):
                        raise ValueError("Invalid handoff timing SSE event")
                    record.update(timing)
                    continue
                index = len(record["token_ids"])
                token = item.get("token_id")
                if (
                    type(token) is not int
                    or token < 0
                    or item.get("request_id") != request_id
                    or type(item.get("index")) is not int
                    or item["index"] != index
                    or type(item.get("finished")) is not bool
                    or item["finished"] != (index + 1 == job.count)
                    or index >= job.count
                ):
                    raise ValueError("Invalid/out-of-order raw token SSE event")
                record["token_ids"].append(token)
                record["token_times_s"].append(time.perf_counter() - origin)
                if index == 0 and on_first:
                    on_first()
                if on_token:
                    on_token(index)
            if not done or len(record["token_ids"]) != job.count:
                raise ValueError(
                    f"Incomplete stream: DONE={done}, tokens={len(record['token_ids'])}/{job.count}"
                )

    try:
        await asyncio.wait_for(collect(), timeout)
        record["ok"] = True
    except Exception as exc:
        record.update(error_type=type(exc).__name__, error=str(exc))
    times = record["token_times_s"]
    gaps = [b - a for a, b in zip(times, times[1:])]
    record.update(
        ttft=times[0] - (planned - origin) if times else None,
        itl_list=gaps,
        tpot=sum(gaps) / len(gaps) if gaps else None,
        e2e=time.perf_counter() - planned,
        output_tokens=len(times),
    )
    # Microsecond precision keeps JSONL small without losing GPU-serving resolution.
    for key in ("token_times_s", "itl_list"):
        record[key] = [round(v, 6) for v in record[key]]
    return record


class Sink:
    def __init__(self, path):
        self.file = Path(path).open("w")
        self.writer = ThreadPoolExecutor(max_workers=1, thread_name_prefix="bench-jsonl")
        self.writes = []

    def add(self, record):
        def write():
            self.file.write(json.dumps(record, separators=(",", ":"), ensure_ascii=False) + "\n")
            self.file.flush()

        self.writes.append(self.writer.submit(write))

    def close(self):
        self.writer.shutdown(wait=True)
        try:
            for future in self.writes:
                future.result()
        finally:
            self.file.close()


async def idle_health(url, timeout=60):
    deadline = time.monotonic() + timeout
    while True:
        state = await get_json(url.rstrip("/") + "/health")
        if state.get("protocol") != PROTOCOL:
            raise ValueError("Target is not the benchmark raw-token adapter")
        workers = state.get("workers", state.get("backends", [state]))
        directory = state.get("directory", {})
        if directory.get("quarantined_pages", 0):
            raise RuntimeError("Historical pool contains quarantined pages")
        if (
            all(
                w.get("active_requests") == 0 and w.get("protected_tokens", 0) == 0 for w in workers
            )
            and not any(directory.get(k, 0) for k in ("readers", "staged_pages"))
            and not any(state.get("inflight", []))
        ):
            return state
        if time.monotonic() > deadline:
            raise TimeoutError("Inference requests/history readers did not drain")
        await asyncio.sleep(0.1)


async def closed_loop(url, jobs, concurrency, sink, **kwargs):
    pending, records = asyncio.Queue(), []
    for job in jobs:
        pending.put_nowait(job)

    async def lane():
        while not pending.empty():
            job = pending.get_nowait()
            record = await measure(url, job, **kwargs)
            records.append(record)
            sink.add(record)

    await asyncio.gather(*(lane() for _ in range(concurrency)))
    return records


async def run_e1(url, factory, load, *, group, output, timeout=300):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    prefixes = factory.prefixes(load)
    dump_json(
        output / "workload.json",
        {
            "config": asdict(load),
            "prefix_ids": prefixes,
            "generator": "TokenFactory/e1, Zipf s=1; suffixes never include sampled outputs",
        },
    )
    sink, phases = Sink(output / "requests.jsonl"), []

    async def phase(label, jobs, concurrency, kind):
        before = await idle_health(url)
        started = time.perf_counter()
        records = await closed_loop(
            url,
            jobs,
            concurrency,
            sink,
            group=group,
            experiment="e1",
            level=label,
            phase=kind,
            origin=started,
            timeout=timeout,
        )
        elapsed = time.perf_counter() - started
        after = await idle_health(url)
        phases.append(
            {
                "level": str(label),
                "phase": kind,
                "elapsed_s": elapsed,
                "before": before,
                "after": after,
                "attempted": len(records),
                "successful": sum(r["ok"] for r in records),
            }
        )
        # Keep capacity failures at c8/c16 visible without skipping that sweep.
        if (kind == "prime" or label == "jit") and any(not r["ok"] for r in records):
            raise RuntimeError(f"E1 {kind} failed; inspect requests.jsonl")

    try:
        await phase(
            "jit",
            [Job(f"jit-{i}", factory.exact(f"jit/{i}", 128), 8) for i in range(4)],
            4,
            "warmup",
        )
        await phase(
            "prime",
            [
                Job(f"prime-{i}", ids, load.e1_output, metadata={"prefix_id": i})
                for i, ids in enumerate(prefixes)
            ],
            1,
            "prime",
        )
        for concurrency in load.e1_concurrency:
            await phase(
                f"warmup-c{concurrency}",
                factory.e1_jobs(load, f"warmup-c{concurrency}", concurrency * 2, prefixes),
                concurrency,
                "warmup",
            )
            await phase(
                concurrency,
                factory.e1_jobs(load, f"c{concurrency}", load.e1_requests, prefixes),
                concurrency,
                "measure",
            )
            print(
                f"[{group}/e1/c{concurrency}] {phases[-1]['successful']}/{phases[-1]['attempted']}",
                flush=True,
            )
    finally:
        sink.close()
        dump_json(output / "phases.json", phases)


async def run_e2(url, factory, load, *, group, output, timeout=300):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    sink, phases = Sink(output / "requests.jsonl"), []
    dump_json(
        output / "workload.json",
        {
            "config": asdict(load),
            "load_mode": "closed-loop background; open-loop Poisson bursts; no retries",
        },
    )
    try:
        for qps in load.burst_qps:
            # Cover background batch and long-input shapes before the measurement window.
            warm = [
                Job(
                    f"warm-bg-{i}",
                    factory.exact(f"e2/background/{i}", load.background_input),
                    min(load.background_output, 32),
                    "background",
                )
                for i in range(load.background_streams)
            ]
            warm += (
                [
                    Job(
                        f"warm-burst-{qps}",
                        factory.exact("e2/warm-burst", load.burst_max),
                        load.burst_output,
                        "burst",
                    )
                ]
                if qps > 0
                else []
            )
            warm_results = await closed_loop(
                url,
                warm,
                load.background_streams,
                sink,
                group=group,
                experiment="e2",
                level=qps,
                phase="warmup",
                origin=time.perf_counter(),
                timeout=timeout,
            )
            if any(not r["ok"] for r in warm_results):
                raise RuntimeError("E2 warmup failed; inspect requests.jsonl")
            before = await idle_health(url)
            bursts = factory.e2_bursts(load, qps)  # Construct all scheduled payloads before timing.
            origin = time.perf_counter()
            bounds = {"end": float("inf")}
            ready = [asyncio.Event() for _ in range(load.background_streams)]
            first_seen = [False] * load.background_streams
            records = []

            async def background(lane):
                i = 0
                while time.perf_counter() < bounds["end"]:

                    def first():
                        if load.background_ready_tokens == 1:
                            first_seen[lane] = True
                            ready[lane].set()

                    def progress(index):
                        if index + 1 >= load.background_ready_tokens:
                            first_seen[lane] = True
                            ready[lane].set()

                    job = Job(
                        f"bg-{lane}-{i}",
                        warm[lane].ids,
                        load.background_output,
                        "background",
                        {"lane": lane},
                    )
                    record = await measure(
                        url,
                        job,
                        group=group,
                        experiment="e2",
                        level=qps,
                        phase="measure",
                        origin=origin,
                        timeout=timeout,
                        on_first=first,
                        on_token=progress,
                    )
                    records.append(record)
                    sink.add(record)
                    ready[lane].set()  # Failed startup must fail the barrier promptly.
                    i += 1
                    if not record["ok"]:
                        return  # Do not silently replace a failed sustained stream.

            tasks = [asyncio.create_task(background(i)) for i in range(load.background_streams)]
            try:
                await asyncio.wait_for(asyncio.gather(*(e.wait() for e in ready)), timeout)
                if not all(first_seen) or any(t.done() for t in tasks):
                    raise RuntimeError("Could not establish all background Decode streams")
                window_start = time.perf_counter()
                bounds["end"] = window_start + load.e2_seconds

                async def burst(offset, job):
                    planned = window_start + offset
                    await asyncio.sleep(max(0, planned - time.perf_counter()))
                    record = await measure(
                        url,
                        job,
                        group=group,
                        experiment="e2",
                        level=qps,
                        phase="measure",
                        origin=origin,
                        timeout=timeout,
                        planned=planned,
                    )
                    records.append(record)
                    sink.add(record)

                tasks += [asyncio.create_task(burst(offset, job)) for offset, job in bursts]
                await asyncio.sleep(max(0, bounds["end"] - time.perf_counter()))
                await asyncio.gather(
                    *tasks
                )  # Finish every scheduled attempt, including slow/failed ones.
                elapsed = time.perf_counter() - origin
                after = await idle_health(url)
                phases.append(
                    {
                        "level": str(qps),
                        "phase": "measure",
                        "elapsed_s": elapsed,
                        "window_start_s": window_start - origin,
                        "window_end_s": bounds["end"] - origin,
                        "scheduled_bursts": len(bursts),
                        "arrival_offsets_s": [t for t, _ in bursts],
                        "background_streams": load.background_streams,
                        "background_ready_tokens": load.background_ready_tokens,
                        "before": before,
                        "after": after,
                        "background_broken": sum(
                            not r["ok"] for r in records if r["cohort"] == "background"
                        ),
                    }
                )
                print(
                    f"[{group}/e2/qps={qps}] {len(bursts)} bursts, background_broken={phases[-1]['background_broken']}",
                    flush=True,
                )
            finally:
                bounds["end"] = 0
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        sink.close()
        dump_json(output / "phases.json", phases)


async def main_async(args):
    load = LoadConfig.from_args(args)
    factory = load_factory(args.model_path, args.seed)
    action = run_e1 if args.experiment == "e1" else run_e2
    await action(
        args.url, factory, load, group=args.group, output=args.output_dir, timeout=args.timeout
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--group", choices=("a", "b"), required=True)
    parser.add_argument("--experiment", choices=("e1", "e2"), required=True)
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--smoke", action="store_true")
    add_load_arguments(parser)
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
