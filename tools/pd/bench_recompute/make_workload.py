#!/usr/bin/env python3
"""Prepare fixed raw-token synthetic P1 controls using a local tokenizer only."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--lengths", default="512,2048,4096,8192")
    p.add_argument("--seed", type=int, default=20261129)
    return p


def make_cases(tokenizer, lengths: list[int], seed: int):
    rng = random.Random(seed)

    def block(text: str, length: int):
        ids = tokenizer.encode(text, add_special_tokens=False)
        if not ids:
            raise ValueError("tokenizer returned no tokens")
        return (ids * ((length + len(ids) - 1) // len(ids)))[:length]

    cases = []
    for n in lengths:
        if n < 512 or n % 256:
            raise ValueError("synthetic lengths must be multiples of 256 and >=512")
        count = (n - 256) // 256
        fragments = [block(
            f"Document {i}: The project code is item{i + 101}. "
            "This record describes a local archive and its associated measurements. "
            "Keep the source text intact when comparing the records.\n", 256)
            for i in range(count)]
        source = block("Source collection. Read the archive records in order.\n", 256)
        for fragment in fragments:
            source.extend(fragment)
        order = list(range(count))
        rng.shuffle(order)
        target = block("Different question and context. Review these records.\n", 16)
        mappings = []
        for source_id in order:
            dst = len(target)
            target.extend(fragments[source_id])
            mappings.append({"source_start": 256 * (source_id + 1),
                             "target_start": dst, "length": 256})
        target.extend(block("Explain the project records briefly. Answer:\n", n - len(target)))
        for mode, chosen in (("nohit", []), ("lowhit", mappings[:1]), ("highhit", mappings)):
            cases.append({"id": f"synthetic-{n}-{mode}", "purpose": "synthetic",
                          "source_token_ids": source, "input_token_ids": target,
                          "matches": chosen})
    return cases


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.output.exists():
        raise SystemExit(f"Refusing to overwrite {args.output}")
    model = args.model_path.resolve()
    if not model.is_dir() or not (model / "config.json").is_file():
        raise SystemExit("--model-path must be an existing local model directory")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    lengths = [int(x) for x in args.lengths.split(",")]
    if len(set(lengths)) != len(lengths):
        raise SystemExit("duplicate lengths are not allowed")
    cases = make_cases(tokenizer, lengths, args.seed)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as f:
        for case in cases:
            f.write(json.dumps(case, ensure_ascii=False) + "\n")
    print(f"Wrote {len(cases)} synthetic cases to {args.output}; "
          "no quality labels or model weights")


if __name__ == "__main__":
    main()
