#!/usr/bin/env python3
"""Generate frozen length/coverage cells using a local tokenizer, without weights."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.pd.bench_recompute.length_coverage import (  # noqa: E402
    COVERAGES, LENGTHS, make_bundle, write_bundle,
)


def build_parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--lengths", default=",".join(map(str, LENGTHS)))
    p.add_argument("--coverages", default=",".join(COVERAGES), help="Exact fractions, e.g. 0,0.25,0.5,0.75")
    p.add_argument("--seed", type=int, default=20261129)
    p.add_argument("--targets", type=int, default=16)
    p.add_argument("--warmup-targets", type=int, default=8)
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.output_dir.exists():
        raise SystemExit(f"Refusing to overwrite {args.output_dir}")
    model = args.model_path.resolve()
    if not model.is_dir() or not (model / "config.json").is_file():
        raise SystemExit("--model-path must be an existing local model directory")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True, trust_remote_code=False)
    manifest, files = make_bundle(tokenizer, tuple(map(int, args.lengths.split(","))),
        args.coverages.split(","), seed=args.seed, targets=args.targets, warmups=args.warmup_targets)
    path = write_bundle(args.output_dir, manifest, files)
    print(f"Wrote {len(manifest['cells'])} frozen cells: {path}; synthetic quality UNASSESSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
