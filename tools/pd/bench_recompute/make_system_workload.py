#!/usr/bin/env python3
"""Create synthetic P5 source-pool controls using only a local tokenizer.

Cases use deterministic ordinary-token sampling to control *actual* content
coverage; they carry no task-quality labels. Natural labeled workloads should
be supplied separately. A 512-token lowhit/highhit case both cover 256 tokens:
the cohort name is not a universal coverage threshold.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.pd.bench_recompute.system_workload import load_system_cases  # noqa: E402


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", default="512,2048,4096,8192")
    parser.add_argument("--seed", type=int, default=20261129)
    parser.add_argument("--cases-per-cohort", type=int, default=1,
                        help="Distinct targets sharing a bounded source corpus")
    return parser


def make_cases(tokenizer, lengths: list[int], seed: int, cases_per_cohort: int = 1):
    if (not lengths or len(set(lengths)) != len(lengths)
            or any(type(n) is not int or not 512 <= n <= 8192 or n % 256 for n in lengths)):
        raise ValueError("lengths must be distinct multiples of 256 in [512,8192]")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if type(cases_per_cohort) is not int or not 1 <= cases_per_cohort <= 4096:
        raise ValueError("cases-per-cohort must be in [1,4096]")
    corpus = (
        "Inference systems manage memory pages, requests, queues, model attention, archives, "
        "latency and token sequences. Different documents contain measurements and project records. "
        "Scientists compare independent experiments across computers and check numerical results. "
        "The city library contains technical reports about languages, computing and energy."
    )
    special = set(tokenizer.all_special_ids)
    pool = sorted(set(tokenizer.encode(corpus, add_special_tokens=False)) - special)
    if len(pool) < 16 or any(type(t) is not int or not 0 <= t < 2**31 for t in pool):
        raise ValueError("local tokenizer corpus needs at least 16 ordinary int32 token IDs")

    def rng(label):
        digest = hashlib.sha256(f"{seed}/{label}".encode()).digest()
        return random.Random(int.from_bytes(digest[:16], "big"))

    def fresh(label, count):
        return rng(label).choices(pool, k=count)

    cases = []
    for n in lengths:
        variants = ((cohort, index) for cohort in ("nohit", "lowhit", "highhit", "prefix")
                    for index in range(cases_per_cohort))
        for cohort, index in variants:
            base = f"synthetic-{n}-{cohort}"
            identity = base if cases_per_cohort == 1 else f"{base}-{index:04d}"
            source, target = fresh(base + "/source", n), fresh(identity + "/target", n)
            matches = []
            if cohort == "lowhit":
                # A shifted source block is the only available 256-token unit.
                start, dst = 256, 32
                target[dst:dst + 256] = source[start:start + 256]
                matches.append({"source_start": start, "target_start": dst, "length": 256})
            elif cohort == "highhit":
                order = list(range(1, n // 256))
                rng(identity + "/order").shuffle(order)
                if len(order) > 1 and order == sorted(order):
                    order = order[1:] + order[:1]
                for index, block in enumerate(order):
                    start, dst = block * 256, 16 + index * 256
                    target[dst:dst + 256] = source[start:start + 256]
                    matches.append({"source_start": start, "target_start": dst, "length": 256})
            elif cohort == "prefix":
                length = n - 256
                target[:length] = source[:length]
                matches.append({"source_start": 0, "target_start": 0, "length": length})
            cases.append({"id": identity, "purpose": "synthetic", "cohort": cohort,
                          "source_token_ids": source, "input_token_ids": target, "matches": matches})
    # Validate without a temporary file, including cross-case source coverage.
    from tools.pd.bench_recompute.system_workload import SystemCase, validate_pool_coverage

    objects = [SystemCase(case["id"], tuple(case["source_token_ids"]), tuple(case["input_token_ids"]),
                          tuple((m["source_start"], m["target_start"], m["length"])
                                for m in case["matches"]), cohort=case["cohort"]) for case in cases]
    validate_pool_coverage(objects)
    return cases


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    model = args.model_path.resolve()
    if not model.is_dir() or not (model / "config.json").is_file():
        raise SystemExit("--model-path must be an existing local model directory")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    cases = make_cases(tokenizer, [int(item) for item in args.lengths.split(",")], args.seed,
                       args.cases_per_cohort)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as handle:
        for case in cases:
            handle.write(json.dumps(case, ensure_ascii=False) + "\n")
    loaded = load_system_cases(args.output)
    print(f"Wrote {len(loaded)} synthetic P5 cases to {args.output}; "
          "all-source content coverage checked; no quality labels or model weights")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
