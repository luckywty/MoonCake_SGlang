"""Measured two 48-GiB 4090 / 14-vCPU / Qwen3-8B preset.

GPU NUMA 3/4; CPU NUMA 3/7 because node 4 has no allowed CPUs. E0 validates
the measured topology. Explicit CLI values override the preset.
"""

import argparse
import asyncio
import sys

from run_all import build_parser, execute

BASE = [
    "--gpus",
    "0,1",
    "--gpu-numa-nodes",
    "3,4",
    "--cpu-numa-nodes",
    "3,7",
    "--history-nodes",
    "3,4",
    "--worker-cpus",
    "25-30",
    "56-61",
    "--frontend-cpus",
    "62-63",
    "--b-transfer-mode",
    "shared_pool_handoff",
    "--e1-hbm-gib",
    "8",
    "--dram-gib",
    "32",
    "--hash-workers",
    "2",
    "--max-running-requests",
    "64",
    "--pd-stream-workers",
    "256",
    "--max-prefill-length",
    "8192",
    "--pd-dram-batch-pages",
    "128",
    "--pd-handoff-queue-size",
    "64",
    "--pd-handoff-queue-timeout",
    "120",
    "--prefix-count",
    "48",
    "--background-streams",
    "12",
    "--background-ready-tokens",
    "2",
    "--groups",
    "a,b",
]
STAGES = {
    "smoke": [
        "--experiments",
        "e0,e1,e2",
        "--smoke",
        "--e1-hbm-gib",
        "0.125",
        "--dram-gib",
        "1",
        "--prefix-count",
        "16",
        "--background-streams",
        "2",
    ],
    "pilot": [
        "--experiments",
        "e0,e2",
        "--burst-qps",
        "0,0.25,0.5,1,2,4",
        "--e2-seconds",
        "30",
    ],
    "full": [
        "--experiments",
        "e0,e1,e2",
        "--e1-concurrency",
        "4,8,12",
        "--e1-requests",
        "192",
        "--burst-qps",
        "0,0.5,1,2",
        "--e2-seconds",
        "120",
    ],
    "stress": [
        "--experiments",
        "e0,e1,e2",
        "--e1-concurrency",
        "16,32",
        "--e1-requests",
        "128",
        "--burst-qps",
        "0,2,4,8",
        "--e2-seconds",
        "60",
    ],
}


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--stage", choices=tuple(STAGES), default="smoke")
    stage = selector.parse_known_args(argv)[0].stage
    parser = build_parser()
    parser.description = __doc__
    parser.add_argument("--stage", choices=tuple(STAGES), default="smoke")
    parser.add_argument("--model-profile", choices=("qwen3-8b",), default="qwen3-8b")
    parser.set_defaults(hardware_profile="2x4090-48g-numa3-4")
    return parser.parse_args([*BASE, *STAGES[stage], *argv])


def main():
    sys.exit(asyncio.run(execute(parse_args())))


if __name__ == "__main__":
    main()
