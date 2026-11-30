"""Measured EPYC 7543 / two 24-GiB 4090 preset; Qwen3-4B by default.

Stages: smoke (functional gate), pilot (30 s/rate), full (primary E1/E2),
stress (capacity stress). --model-profile qwen3-8b retains the previous preset.
Explicit CLI values override both machine and model defaults.
"""

import argparse
import asyncio
import sys

from run_all import build_parser, execute

BASE = [
    "--gpus",
    "0,1",
    "--gpu-numa-nodes",
    "2,0",
    "--cpu-numa-nodes",
    "2,0",
    "--history-nodes",
    "0,2",
    "--worker-cpus",
    "16-21",
    "1-6",
    "--frontend-cpus",
    "22-23",
    "--b-transfer-mode",
    "shared_pool_handoff",
    "--dram-gib",
    "16",
    "--hash-workers",
    "2",
    "--max-running-requests",
    "32",
    "--pd-stream-workers",
    "128",
    "--max-prefill-length",
    "4096",
    "--pd-handoff-queue-size",
    "32",
    "--pd-handoff-queue-timeout",
    "120",
    "--background-ready-tokens",
    "2",
    "--groups",
    "a,b",
]
MODELS = {
    "qwen3-4b": [
        "--e1-hbm-gib",
        "4",
        "--prefix-count",
        "24",
        "--background-streams",
        "12",
        "--pd-dram-batch-pages",
        "64",
    ],
    "qwen3-8b": [
        "--e1-hbm-gib",
        "3",
        "--prefix-count",
        "16",
        "--background-streams",
        "8",
        "--pd-dram-batch-pages",
        "8",
    ],
}
STAGES = {
    "smoke": [
        "--experiments",
        "e0,e1,e2",
        "--smoke",
        "--e1-hbm-gib",
        "0.125",
        "--dram-gib",
        "1",
        "--background-streams",
        "2",
    ],
    "pilot": ["--experiments", "e0,e2", "--burst-qps", "0,0.25,0.5,1,2", "--e2-seconds", "30"],
    "full": [
        "--experiments",
        "e0,e1,e2",
        "--e1-concurrency",
        "1,2,4",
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
        "8,16",
        "--e1-requests",
        "96",
        "--burst-qps",
        "0,2,4",
        "--e2-seconds",
        "60",
    ],
}
MODEL_STAGES = {
    "qwen3-4b": {
        "pilot": ["--burst-qps", "0,0.25,0.5,1,2,4"],
        "stress": ["--burst-qps", "0,2,4,8"],
    },
    "qwen3-8b": {},
}


def parse_args(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--stage", choices=tuple(STAGES), default="smoke")
    selector.add_argument("--model-profile", choices=tuple(MODELS), default="qwen3-4b")
    selected = selector.parse_known_args(argv)[0]
    stage, model = selected.stage, selected.model_profile
    parser = build_parser()
    parser.description = __doc__
    parser.add_argument("--stage", choices=tuple(STAGES), default="smoke")
    parser.add_argument(
        "--model-profile",
        choices=tuple(MODELS),
        default="qwen3-4b",
        help="Workload/budget preset only; --model-path always selects the actual read-only model",
    )
    parser.set_defaults(hardware_profile="epyc7543-2x4090-24g")
    return parser.parse_args(
        [
            *BASE,
            *MODELS[model],
            *STAGES[stage],
            *MODEL_STAGES[model].get(stage, []),
            *argv,
        ]
    )


def main():
    sys.exit(asyncio.run(execute(parse_args())))


if __name__ == "__main__":
    main()
