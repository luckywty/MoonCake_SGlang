"""Fixed raw-token P5 workloads with verified source-pool coverage.

``matches`` describes expected content availability after *all* source prompts
are warmfilled. It is not an instruction to the online catalog. The loader
rejects hidden matches rather than labelling a source-containing target nohit.
No torch, GPU, tokenizer or model is imported by this module.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

FRAGMENT_TOKENS = 256
PAGE_TOKENS = 16
MAX_PROMPT_TOKENS = 8192


@dataclass(frozen=True)
class SystemCase:
    case_id: str
    source_token_ids: tuple[int, ...]
    input_token_ids: tuple[int, ...]
    matches: tuple[tuple[int, int, int], ...]
    purpose: str = "synthetic"
    cohort: str = "nonprefix"
    expected_token_ids: tuple[int, ...] = ()
    teacher_token_ids: tuple[int, ...] = ()

    @property
    def expected_matched_tokens(self) -> int:
        return sum(length for _, _, length in self.matches)

    @property
    def expected_coverage(self) -> float:
        return self.expected_matched_tokens / len(self.input_token_ids)


def _tokens(value, name: str, *, minimum: int = 1) -> tuple[int, ...]:
    if not isinstance(value, list) or not minimum <= len(value) <= MAX_PROMPT_TOKENS:
        raise ValueError(f"{name} requires {minimum}..{MAX_PROMPT_TOKENS} token IDs")
    if any(type(token) is not int or not 0 <= token < 2**31 for token in value):
        raise ValueError(f"{name} must contain nonnegative int32 token IDs")
    return tuple(value)


def available_target_starts(
    sources: Iterable[Sequence[int]], target: Sequence[int],
) -> tuple[int, ...]:
    """Mirror the catalog's aligned source units and nonoverlapping query scan.

    This checks token identity and geometry only; live READY pages, bounded
    lookup budget, eviction and final grants still determine actual GPU reuse.
    ``exact_prefix_length=0`` matches the current online recompute path.
    """
    contents = {
        tuple(source[start:start + FRAGMENT_TOKENS])
        for source in sources
        for start in range(0, len(source) - FRAGMENT_TOKENS + 1, FRAGMENT_TOKENS)
    }
    starts, next_allowed = [], 0
    for offset in range(0, len(target) - FRAGMENT_TOKENS + 1, PAGE_TOKENS):
        if offset >= next_allowed and tuple(target[offset:offset + FRAGMENT_TOKENS]) in contents:
            starts.append(offset)
            next_allowed = offset + FRAGMENT_TOKENS
    return tuple(starts)


def validate_pool_coverage(cases: Sequence[SystemCase]) -> None:
    """Reject declared coverage that differs from all warmfill source prompts."""
    sources = tuple(case.source_token_ids for case in cases)
    for case in cases:
        expected = tuple(sorted(
            target + offset
            for _, target, length in case.matches
            for offset in range(0, length, FRAGMENT_TOKENS)
        ))
        actual = available_target_starts(sources, case.input_token_ids)
        if actual != expected:
            raise ValueError(
                f"{case.case_id}: matches do not describe all-source coverage; "
                f"declared target starts={expected}, available target starts={actual}"
            )
        if case.cohort == "nohit" and actual:
            raise ValueError(f"{case.case_id}: nohit cohort has available source content")
        if case.cohort == "prefix":
            if not expected or expected != tuple(range(0, len(expected) * 256, 256)):
                raise ValueError(f"{case.case_id}: prefix cohort needs a continuous accurate prefix")
            prefix_length = len(expected) * FRAGMENT_TOKENS
            if case.source_token_ids[:prefix_length] != case.input_token_ids[:prefix_length]:
                raise ValueError(f"{case.case_id}: prefix content differs from source prefix")


def load_system_cases(path: Path) -> list[SystemCase]:
    allowed = {
        "id", "source_token_ids", "input_token_ids", "matches", "purpose", "cohort",
        "teacher_token_ids", "expected_token_ids",
    }
    cases, seen = [], set()
    for number, line in enumerate(Path(path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        raw = json.loads(line)
        if not isinstance(raw, dict) or set(raw) - allowed:
            raise ValueError(f"line {number}: invalid/unknown system workload fields")
        name = raw.get("id")
        if not isinstance(name, str) or not name or len(name.encode()) > 256 or name in seen:
            raise ValueError(f"line {number}: case id must be unique and 1..256 UTF-8 bytes")
        seen.add(name)
        source = _tokens(raw.get("source_token_ids"), f"{name}.source_token_ids", minimum=256)
        target = _tokens(raw.get("input_token_ids"), f"{name}.input_token_ids", minimum=512)
        if len(source) % FRAGMENT_TOKENS or len(target) % FRAGMENT_TOKENS:
            raise ValueError(f"{name}: source and target lengths must be multiples of 256")
        matches, occupied = [], set()
        if not isinstance(raw.get("matches"), list):
            raise ValueError(f"{name}: matches must be a list")
        for item in raw["matches"]:
            if not isinstance(item, dict) or set(item) != {"source_start", "target_start", "length"}:
                raise ValueError(f"{name}: invalid fragment mapping")
            src, dst, length = (item[key] for key in ("source_start", "target_start", "length"))
            if (any(type(value) is not int for value in (src, dst, length)) or src < 0 or dst < 0
                    or length < 256 or src % 256 or dst % 16 or length % 256):
                raise ValueError(f"{name}: fragment mappings require source256/target16 alignment")
            if src + length > len(source) or dst + length > len(target):
                raise ValueError(f"{name}: fragment mapping outside sequence")
            covered = set(range(dst, dst + length))
            if occupied & covered or source[src:src + length] != target[dst:dst + length]:
                raise ValueError(f"{name}: overlapping or nonidentical fragment mapping")
            occupied.update(covered)
            matches.append((src, dst, length))
        purpose = raw.get("purpose", "synthetic")
        cohort = raw.get("cohort", "nonprefix")
        if purpose not in ("synthetic", "quality"):
            raise ValueError(f"{name}: purpose must be synthetic or quality")
        if cohort not in ("nonprefix", "nohit", "lowhit", "highhit", "prefix"):
            raise ValueError(f"{name}: unsupported cohort")
        expected = _tokens(raw.get("expected_token_ids", []), f"{name}.expected_token_ids", minimum=0)
        teacher = _tokens(raw.get("teacher_token_ids", []), f"{name}.teacher_token_ids", minimum=0)
        if purpose == "quality" and not expected:
            raise ValueError(f"{name}: quality cases require expected_token_ids")
        cases.append(SystemCase(name, source, target, tuple(matches), purpose, cohort, expected, teacher))
    if not cases:
        raise ValueError("system workload is empty")
    validate_pool_coverage(cases)
    return cases
