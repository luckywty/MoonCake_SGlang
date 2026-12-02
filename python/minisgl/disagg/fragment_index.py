"""Bounded, CPU-only non-prefix content hints; ownership remains in the directory.

Only complete 256-token source blocks are registered. Query starts advance by
16 tokens. A rolling fingerprint is only a filter: every candidate is compared
token by token, and the directory must revalidate READY/generation before claim.
"""

from __future__ import annotations

import hashlib
import math
import re
import struct
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Callable, Sequence

from .shared_dram_pool import SharedPage

FRAGMENT_TOKENS = 256
PAGE_TOKENS = 16
_ROLL_BASE = 257
_ROLL_MASK = (1 << 64) - 1
_ROLL_HIGH = pow(_ROLL_BASE, FRAGMENT_TOKENS - 1, 1 << 64)


def _identity(value: str, name: str) -> None:
    if not isinstance(value, str) or not 1 <= len(value.encode("utf-8")) <= 256:
        raise ValueError(f"invalid fragment {name}")


def _domain(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("invalid fragment domain")


def _tokens(value: tuple[int, ...]) -> None:
    if any(type(t) is not int or not 0 <= t < 2**31 for t in value):
        raise ValueError("fragment tokens must be nonnegative int32")


def _page_key(page: SharedPage) -> tuple[int, int, int, str]:
    return page.numa_id, page.slot_id, page.generation, page.page_hash


def _fingerprint(tokens: Sequence[int]) -> int:
    value = 0
    for token in tokens:
        value = (value * _ROLL_BASE + token + 1) & _ROLL_MASK
    return value


def _windows(tokens: tuple[int, ...], start: int):
    """Yield page-aligned starts and incrementally updated 256-token filters."""
    if start + FRAGMENT_TOKENS > len(tokens):
        return
    value = _fingerprint(tokens[start:start + FRAGMENT_TOKENS])
    yield start, value
    for offset in range(start + PAGE_TOKENS, len(tokens) - FRAGMENT_TOKENS + 1, PAGE_TOKENS):
        for index in range(offset - PAGE_TOKENS, offset):
            value = (value - (tokens[index] + 1) * _ROLL_HIGH) & _ROLL_MASK
            value = (value * _ROLL_BASE + tokens[index + FRAGMENT_TOKENS] + 1) & _ROLL_MASK
        yield offset, value


@dataclass(frozen=True)
class FragmentIndexConfig:
    """Explicit opt-in and finite metadata/query bounds for the P2 catalog."""

    enabled: bool = False
    max_records: int = 4096
    max_sources_per_digest: int = 4
    max_candidates: int = 128
    max_prompt_tokens: int = 8192
    query_budget_ms: float = 20.0

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("fragment index enabled must be boolean")
        for name in (
            "max_records", "max_sources_per_digest", "max_candidates", "max_prompt_tokens"
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"fragment index {name} must be a positive integer")
        if (type(self.query_budget_ms) not in (int, float)
                or not math.isfinite(self.query_budget_ms) or self.query_budget_ms <= 0):
            raise ValueError("fragment query budget must be finite and positive")


@dataclass(frozen=True)
class FragmentRecord:
    """Immutable metadata for one EXACT source block, without reader leases.

    ``domain_id`` binds the model/RoPE/cache domain. ``source_start`` is the
    original Prompt position. The catalog cannot certify EXACT/READY: the
    directory verifies the full prefix hash chain and pages before registration.
    """

    record_id: str
    domain_id: str
    source_id: str
    source_start: int
    token_ids: tuple[int, ...]
    pages: tuple[SharedPage, ...]

    def __post_init__(self):
        _identity(self.record_id, "record id")
        _identity(self.source_id, "source id")
        _domain(self.domain_id)
        if type(self.source_start) is not int or self.source_start < 0 or self.source_start % 256:
            raise ValueError("fragment source must start at a 256-token boundary")
        if not isinstance(self.token_ids, tuple) or len(self.token_ids) != FRAGMENT_TOKENS:
            raise ValueError("fragment source requires exactly 256 immutable token IDs")
        _tokens(self.token_ids)
        if not isinstance(self.pages, tuple) or len(self.pages) != FRAGMENT_TOKENS // PAGE_TOKENS:
            raise ValueError("fragment source requires 16 complete pages")
        for page in self.pages:
            if not isinstance(page, SharedPage):
                raise ValueError("fragment source needs SharedPage descriptors")
            SharedPage.from_object(page.to_object())
            if page.lease_id:
                raise ValueError("fragment records must not own reader leases")
        if len({(p.numa_id, p.slot_id) for p in self.pages}) != len(self.pages):
            raise ValueError("fragment source contains duplicate physical pages")

    def to_object(self) -> dict:
        return {"record_id": self.record_id, "domain_id": self.domain_id,
                "source_id": self.source_id, "source_start": self.source_start,
                "token_ids": list(self.token_ids), "pages": [p.to_object() for p in self.pages]}

    @classmethod
    def from_object(cls, data: dict) -> FragmentRecord:
        if (not isinstance(data, dict) or set(data) != {
            "record_id", "domain_id", "source_id", "source_start", "token_ids", "pages"
        } or not isinstance(data["token_ids"], list) or not isinstance(data["pages"], list)):
            raise ValueError("invalid fragment record")
        return cls(data["record_id"], data["domain_id"], data["source_id"], data["source_start"],
                   tuple(data["token_ids"]),
                   tuple(SharedPage.from_object(p) for p in data["pages"]))


@dataclass(frozen=True)
class FragmentMatch:
    """A page-aligned candidate hint, never proof of a live source-page claim."""

    record_id: str
    source_start: int
    target_start: int
    length: int = FRAGMENT_TOKENS

    def __post_init__(self):
        _identity(self.record_id, "record id")
        if (type(self.source_start) is not int or self.source_start < 0 or self.source_start % 256
                or type(self.target_start) is not int or self.target_start < 0
                or self.target_start % PAGE_TOKENS or type(self.length) is not int
                or self.length != FRAGMENT_TOKENS):
            raise ValueError("invalid aligned fragment match")

    def to_object(self) -> dict:
        return {"record_id": self.record_id, "source_start": self.source_start,
                "target_start": self.target_start, "length": self.length}

    @classmethod
    def from_object(cls, data: dict) -> FragmentMatch:
        if not isinstance(data, dict) or set(data) != {
            "record_id", "source_start", "target_start", "length"
        }:
            raise ValueError("invalid fragment match")
        return cls(**data)


class FragmentCatalog:
    """Finite content index with generation-qualified, incremental invalidation.

    Candidate checks and returned matches are bounded by ``max_candidates``.
    Budget exhaustion yields only the valid hints found so far; callers must
    treat uncovered tokens as misses. Page liveness remains the directory's
    responsibility. Disabled catalogs allocate no record/bucket/reverse index.
    """

    def __init__(self, config: FragmentIndexConfig, *, clock: Callable[[], float] = time.monotonic):
        self.config, self.clock = config, clock
        self.lock = threading.RLock()
        self._records = OrderedDict() if config.enabled else None
        self._buckets = {} if config.enabled else None
        self._contents = {} if config.enabled else None
        self._keys = {} if config.enabled else None
        self._pages = {} if config.enabled else None
        self._stats = {"evictions": 0, "invalidations": 0, "lookups": 0, "query_truncations": 0}

    def register(self, record: FragmentRecord) -> bool:
        if not isinstance(record, FragmentRecord):
            raise ValueError("fragment registration needs a FragmentRecord")
        if not self.config.enabled:
            return False
        with self.lock:
            old = self._records.get(record.record_id)
            if old is not None:
                if old != record:
                    raise ValueError("conflicting fragment record identity")
                self._records.move_to_end(record.record_id)
                return True
            content = (
                record.domain_id, hashlib.sha256(struct.pack("<256i", *record.token_ids)).digest()
            )
            sources = self._contents.get(content)
            if sources is not None and len(sources) >= self.config.max_sources_per_digest:
                self._remove(next(iter(sources)))
                self._stats["evictions"] += 1
            if len(self._records) >= self.config.max_records:
                self._remove(next(iter(self._records)))
                self._stats["evictions"] += 1
            key = record.domain_id, _fingerprint(record.token_ids)
            self._records[record.record_id] = record
            self._keys[record.record_id] = key, content
            self._buckets.setdefault(key, OrderedDict())[record.record_id] = None
            self._contents.setdefault(content, OrderedDict())[record.record_id] = None
            for page in record.pages:
                self._pages.setdefault(_page_key(page), set()).add(record.record_id)
            return True

    def get(self, record_id: str) -> FragmentRecord | None:
        _identity(record_id, "record id")
        with self.lock:
            return self._records.get(record_id) if self.config.enabled else None

    def lookup_candidates(self, tokens: Sequence[int], domain_id: str, *,
                          exact_prefix_length: int = 0, preferred_numa_id: int | None = None
                          ) -> tuple[FragmentMatch, ...]:
        _domain(domain_id)
        started = self.clock()
        if not isinstance(tokens, Sequence) or len(tokens) > self.config.max_prompt_tokens:
            raise ValueError("fragment query exceeds its input bounds")
        ids = tuple(tokens)
        _tokens(ids)
        if (len(ids) > self.config.max_prompt_tokens
                or type(exact_prefix_length) is not int or not 0 <= exact_prefix_length <= len(ids)
                or exact_prefix_length % PAGE_TOKENS
                or (preferred_numa_id is not None
                    and (type(preferred_numa_id) is not int or preferred_numa_id < 0))):
            raise ValueError("fragment query exceeds its input/alignment bounds")
        if not self.config.enabled:
            return ()
        deadline = started + self.config.query_budget_ms / 1000
        with self.lock:
            self._stats["lookups"] += 1
            found, checks, next_allowed, truncated = [], 0, exact_prefix_length, False
            if self.clock() >= deadline:
                self._stats["query_truncations"] += 1
                return ()
            for offset, fingerprint in _windows(ids, exact_prefix_length):
                if self.clock() >= deadline:
                    truncated = True
                    break
                if offset < next_allowed:
                    continue
                best, priority = None, None
                window = ids[offset:offset + FRAGMENT_TOKENS]
                candidates = self._buckets.get((domain_id, fingerprint), ())
                for record_id in candidates:
                    if checks >= self.config.max_candidates or self.clock() >= deadline:
                        truncated = True
                        break
                    checks += 1
                    r = self._records[record_id]
                    if r.token_ids != window:
                        continue
                    cost = (
                        sum(p.numa_id != preferred_numa_id for p in r.pages)
                        if preferred_numa_id is not None else 0
                    )
                    rank = cost, r.source_id, r.record_id
                    if best is None or rank < priority:
                        best, priority = r, rank
                if best is not None:
                    found.append(FragmentMatch(best.record_id, best.source_start, offset))
                    next_allowed = offset + FRAGMENT_TOKENS
                    self._records.move_to_end(best.record_id)
                    content = self._keys[best.record_id][1]
                    self._contents[content].move_to_end(best.record_id)
                if truncated:
                    break
                if checks >= self.config.max_candidates and offset + FRAGMENT_TOKENS < len(ids):
                    truncated = True
                    break
            self._stats["query_truncations"] += truncated
            return tuple(found)

    def invalidate_page(self, page: SharedPage) -> int:
        if not isinstance(page, SharedPage):
            raise ValueError("fragment invalidation needs a SharedPage")
        with self.lock:
            affected = (
                tuple(self._pages.get(_page_key(page), ())) if self.config.enabled else ()
            )
            for record_id in affected:
                self._remove(record_id)
            self._stats["invalidations"] += len(affected)
            return len(affected)

    def clear(self) -> None:
        with self.lock:
            if self.config.enabled:
                for index in (self._records, self._buckets, self._contents, self._keys, self._pages):
                    index.clear()

    def health(self) -> dict:
        with self.lock:
            return {"enabled": self.config.enabled, "records": len(self._records or ()),
                    "contents": len(self._contents or ()), "page_keys": len(self._pages or ()),
                    **self._stats}

    def _remove(self, record_id: str) -> None:
        record = self._records.pop(record_id)
        key, content = self._keys.pop(record_id)
        for index, index_key in ((self._buckets, key), (self._contents, content)):
            group = index[index_key]
            del group[record_id]
            if not group:
                del index[index_key]
        for page in record.pages:
            page_key = _page_key(page)
            records = self._pages[page_key]
            records.remove(record_id)
            if not records:
                del self._pages[page_key]
