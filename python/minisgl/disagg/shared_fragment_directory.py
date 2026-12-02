"""Opt-in P2 fragment metadata and independent DMA-reader ownership.

The directory validates exact READY source pages under its existing lock.
Content matches are hints until an atomic claim protects every source and
output prefix. Source-reader grants survive output adoption independently.
No model execution or v2 P/D descriptor is introduced here.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from dataclasses import dataclass
from uuid import uuid4

from .fragment_index import FragmentCatalog, FragmentIndexConfig, FragmentMatch, FragmentRecord
from .prefix_hash import hash_page
from .protocol import check_transfer_id
from .shared_dram_pool import READY, SharedPage
from .shared_handoff_directory import HandoffLease


@dataclass(frozen=True)
class FragmentReadGrant:
    """Unique source pages owned by P until its H2D completion fence."""

    owner: str
    pages: tuple


class FragmentDirectoryMixin:
    def _init_fragments(self, config):
        self.fragment_config = config if config is not None else FragmentIndexConfig()
        self.fragment_catalog = FragmentCatalog(self.fragment_config, clock=self.clock)
        self.fragment_source_reserved = self.fragment_source_refs = 0
        self.fragment_grants = {}
        self._fragment_completed = OrderedDict()
        self._fragment_waiters = OrderedDict()
        self.fragment_source_busy_count = 0
        self.fragment_source_busy_wait_ms = 0.0

    @staticmethod
    def _fragment_owner(owner):
        if not isinstance(owner, str) or not 1 <= len(owner.encode()) <= 256:
            raise ValueError("invalid fragment owner identity")

    def _fragment_domain(self, domain_id):
        from .shared_dram_directory import _digest

        value = _digest(domain_id)
        if self.domain_id is None or value != self.domain_id:
            raise ValueError("fragment model/RoPE/cache domain differs")
        if self.pool.manifest.page_size != 16:
            raise ValueError("fragment directory requires 16-token pages")
        return value

    def _fragment_tokens(self, tokens):
        ids = tuple(tokens)
        if (
            not ids or len(ids) > self.fragment_config.max_prompt_tokens
            or any(type(t) is not int or not 0 <= t < 2**31 for t in ids)
        ):
            raise ValueError("invalid or oversized fragment token sequence")
        return ids

    @staticmethod
    def _fragment_page(page):
        return SharedPage.from_object(page if isinstance(page, dict) else page.to_object())

    def _fragment_ready(self, page):
        entry = self._entry(page.numa_id, page.slot_id, page.generation, page.page_hash)
        if entry.temporary or entry.state != READY or self.pool.header(
            page.numa_id, page.slot_id
        ) != (page.generation, READY):
            raise ValueError("fragment source must be an exact non-temporary READY page")
        return entry

    @staticmethod
    def _fragment_hashes(ids, domain_id):
        parent = bytes.fromhex(domain_id)
        result = []
        for offset in range(0, len(ids) // 16 * 16, 16):
            parent = hash_page(parent, ids[offset:offset + 16], 16)
            result.append(parent.hex())
        return tuple(result)

    def register_fragments(self, source_id, tokens, pages, domain_id, owner, *, cache_policy="EXACT"):
        """Register non-overlapping 256-token blocks of committed exact KV.

        ``tokens`` is the full original source prompt and ``pages`` contains
        every complete page in order; an incomplete tail is never registered.
        The existing domain root seeds the unchanged prefix hash chain. The
        caller's EXACT declaration does not bypass page/hash/READY checks.
        Disabled directories return no records and retain the old paths.
        """
        if not self.fragment_config.enabled:
            return ()
        self._fragment_owner(owner)
        if cache_policy != "EXACT":
            raise ValueError("only EXACT KV may register as fragment material")
        if not isinstance(source_id, str) or not 1 <= len(source_id.encode()) <= 256:
            raise ValueError("invalid fragment source identity")
        ids = self._fragment_tokens(tokens)
        source_pages = tuple(self._fragment_page(p) for p in pages)
        with self.lock:
            domain_id = self._fragment_domain(domain_id)
            hashes = self._fragment_hashes(ids, domain_id)
            if len(source_pages) != len(hashes):
                raise ValueError("fragment source requires all complete source pages")
            for page, digest in zip(source_pages, hashes, strict=True):
                if page.lease_id or page.page_hash != digest:
                    raise ValueError("fragment page hash differs from full source token chain")
                self._fragment_ready(page)
            records = []
            for start in range(0, len(ids) // 256 * 256, 256):
                block_pages = source_pages[start // 16:(start + 256) // 16]
                identity = json.dumps(
                    [domain_id, source_id, start, [p.to_object() for p in block_pages]],
                    sort_keys=True, separators=(",", ":"),
                ).encode()
                record = FragmentRecord(
                    hashlib.sha256(identity).hexdigest(), domain_id, source_id,
                    start, ids[start:start + 256], block_pages,
                )
                if self.fragment_catalog.register(record):
                    records.append(record)
            return tuple(records)

    def lookup_fragments(self, tokens, domain_id, exact_prefix_length=0, preferred_numa_id=None):
        """Return bounded page-aligned content hints, without taking leases."""
        if not self.fragment_config.enabled:
            return ()
        ids = self._fragment_tokens(tokens)
        with self.lock:
            domain_id = self._fragment_domain(domain_id)
            if preferred_numa_id is not None and (
                type(preferred_numa_id) is not int or preferred_numa_id not in self.free
            ):
                raise ValueError("invalid fragment preferred NUMA node")
            return self.fragment_catalog.lookup_candidates(
                ids, domain_id, exact_prefix_length=exact_prefix_length,
                preferred_numa_id=preferred_numa_id,
            )

    def _fragment_ref(self, entry, delta):
        entry.refcount += delta
        self.fragment_source_refs += delta
        if entry.refcount < 0 or self.fragment_source_refs < 0:
            raise RuntimeError("fragment reader reference underflow")
        self._eligible(entry)

    def _fragment_wait_end(self, owner, transfer_id):
        started = self._fragment_waiters.pop((owner, transfer_id), None)
        if started is not None:
            self.fragment_source_busy_wait_ms += max(0.0, self.clock() - started) * 1000

    def _fragment_source_busy(self, owner, transfer_id):
        """Account observed waiting intervals; the bounded table holds no pages."""
        self.fragment_source_busy_count += 1
        self._fragment_wait_end(owner, transfer_id)
        limit = self.fragment_config.max_records
        while len(self._fragment_waiters) >= limit:
            key, started = self._fragment_waiters.popitem(last=False)
            self.fragment_source_busy_wait_ms += max(0.0, self.clock() - started) * 1000
        self._fragment_waiters[owner, transfer_id] = self.clock()

    def begin_recompute_handoff(
        self, transfer_id, tokens, matches, exact_prefix_pages, preferred_numa_id, owner,
    ):
        """Atomically protect sources and reserve all request-only output pages.

        A source page is charged once per grant even if several matches use it.
        Accurate output-prefix pages get a separate handoff reference. Every
        remaining whole output page and the optional tail are temporary and
        never enter prefix/content indexes. Busy/failure returns no new refs.
        """
        if not self.fragment_config.enabled:
            raise ValueError("fragment recompute directory is disabled")
        check_transfer_id(transfer_id)
        self._fragment_owner(owner)
        ids = self._fragment_tokens(tokens)
        hints = tuple(
            FragmentMatch.from_object(m) if isinstance(m, dict) else m for m in matches
        )
        if not hints or len(hints) > self.fragment_config.max_candidates:
            raise ValueError("recompute claim needs bounded fragment matches")
        if any(not isinstance(hint, FragmentMatch) for hint in hints):
            raise ValueError("invalid fragment match hint")
        prefix_pages = tuple(self._fragment_page(p) for p in exact_prefix_pages)
        whole, tail_tokens = divmod(len(ids), 16)
        size = whole + bool(tail_tokens)
        if (len(prefix_pages) > whole or type(preferred_numa_id) is not int
                or preferred_numa_id not in self.free):
            raise ValueError("invalid recompute output prefix/NUMA plan")
        with self.lock:
            domain_id = self._fragment_domain(self.domain_id)
            if transfer_id in self.handoff_ids:
                raise ValueError("duplicate shared-pool handoff")
            hashes = self._fragment_hashes(ids, domain_id)
            output_prefix = []
            for page, digest in zip(prefix_pages, hashes, strict=False):
                if page.lease_id or page.page_hash != digest:
                    raise ValueError("recompute exact prefix hash mismatch")
                output_prefix.append(self._fragment_ready(page))
            source_entries, records = {}, []
            previous_end = len(prefix_pages) * 16
            for hint in sorted(hints, key=lambda h: h.target_start):
                if hint.target_start < previous_end or hint.target_start + hint.length > len(ids):
                    raise ValueError("overlapping or out-of-range fragment target tokens")
                record = self.fragment_catalog.get(hint.record_id)
                if record is None:
                    raise ValueError("stale fragment source hint")
                if (
                    record.domain_id != domain_id or record.source_start != hint.source_start
                    or ids[hint.target_start:hint.target_start + hint.length] != record.token_ids
                ):
                    raise ValueError("fragment source/target token identity differs")
                for page in record.pages:
                    entry = self._fragment_ready(page)
                    source_entries[page] = entry
                records.append(record)
                previous_end = hint.target_start + hint.length
            source_size = len(source_entries)
            if size + source_size > self.handoff_limit:
                raise ValueError("request and sources exceed handoff pin watermark")
            projected = self.handoff_reserved + size + self.fragment_source_reserved + source_size
            if projected > self.handoff_limit:
                source_blocked = self.handoff_reserved + size <= self.handoff_limit
                if source_blocked:
                    self._fragment_source_busy(owner, transfer_id)
                else:
                    self._fragment_wait_end(owner, transfer_id)
                return {"status": "busy", "reason": "source_watermark" if source_blocked else "handoff_watermark"}
            self._fragment_wait_end(owner, transfer_id)
            sources, prefixes, writes, output, tail = [], [], [], list(output_prefix), None
            try:
                # Protect all sources and shared prefix pages before allocating.
                for entry in source_entries.values():
                    self._touch(entry)
                    self._fragment_ref(entry, 1)
                    sources.append(entry)
                for entry in output_prefix:
                    self._touch(entry)
                    self._handoff_ref(entry, 1)
                    prefixes.append(entry)
                needed = size - len(output_prefix)
                available = sum(len(q) for q in self.free.values()) + len(self.evictable)
                if needed > available:
                    return {"status": "busy", "reason": "capacity"}
                for index in range(len(output_prefix), size):
                    key = hashlib.sha256(f"temporary-recompute:{transfer_id}:{index}".encode()).hexdigest()
                    entry = self._allocate_entry(key, preferred_numa_id, owner, temporary=True)
                    if entry is None:
                        return {"status": "busy", "reason": "capacity"}
                    self.temporary_pages += 1
                    writes.append(entry)
                    if index == whole:
                        tail = entry
                    else:
                        output.append(entry)
                handoff_token, grant_id = uuid4().hex, uuid4().hex
                self.handoffs[handoff_token] = HandoffLease(
                    transfer_id, owner, tuple(output), tuple(writes), tail, tail_tokens,
                    cache_policy="REQUEST_ONLY",
                    page_kinds=tuple("EXACT_HISTORY" if i < len(output_prefix) else "REQUEST_TEMP"
                                     for i in range(whole)),
                    recompute_policy_version=1, prompt_ids=ids,
                )
                self.handoff_ids[transfer_id] = handoff_token
                self.handoff_reserved += size
                source_pages = tuple(source_entries)
                self.fragment_grants[grant_id] = FragmentReadGrant(owner, source_pages)
                self.fragment_source_reserved += source_size
                result = {
                    "status": "allocated", "grant_id": grant_id,
                    "handoff_pin_token": handoff_token,
                    "pages": [e.page.to_object() for e in output],
                    "write_indices": list(range(len(output_prefix), whole)),
                    "tail": tail.page.to_object() if tail else None,
                    "source_pages": [
                        SharedPage(**{**p.to_object(), "lease_id": grant_id}).to_object()
                        for p in source_pages
                    ],
                    "source_fragments": [record.to_object() for record in records],
                    "cache_policy": "REQUEST_ONLY",
                    "page_kinds": list(self.handoffs[handoff_token].page_kinds),
                    "recompute_policy_version": 1,
                }
                sources = prefixes = writes = []
                return result
            finally:
                for entry in sources:
                    self._fragment_ref(entry, -1)
                for entry in prefixes:
                    self._handoff_ref(entry, -1)
                for entry in writes:
                    self._drop(entry)
                    self.temporary_pages -= 1

    def finish_fragment_reads(self, grant_id, owner, *, drained):
        """Return source quota only after the owner confirms its H2D fence.

        Completion is independent of output adoption, commit, or D's reader.
        Replays cannot decrement another grant; recent completions retain owner
        checks in a bounded receipt table. Expired unknown receipts are no-ops.
        """
        self._fragment_owner(owner)
        if not isinstance(grant_id, str) or re.fullmatch(r"[a-f0-9]{32}", grant_id) is None:
            raise ValueError("invalid fragment grant identity")
        if drained is not True:
            raise ValueError("fragment reads need a completed DMA drain fence")
        with self.lock:
            record = self.fragment_grants.get(grant_id)
            expected_owner = record.owner if record is not None else self._fragment_completed.get(grant_id)
            if expected_owner is not None and expected_owner != owner:
                raise ValueError("fragment source grant belongs to another owner")
            if record is None:
                return True
            entries = tuple(self._fragment_ready(page) for page in record.pages)
            for entry in entries:
                self._fragment_ref(entry, -1)
            self.fragment_source_reserved -= len(record.pages)
            del self.fragment_grants[grant_id]
            self._fragment_completed[grant_id] = owner
            while len(self._fragment_completed) > self.fragment_config.max_records:
                self._fragment_completed.popitem(last=False)
            return True

    def _disconnect_fragments(self, owner, *, drained):
        if drained:
            for grant_id, record in list(self.fragment_grants.items()):
                if record.owner == owner:
                    self.finish_fragment_reads(grant_id, owner, drained=True)
        for key in list(self._fragment_waiters):
            if key[0] == owner:
                self._fragment_wait_end(*key)

    def _fragment_health(self):
        return {
            "fragment_source_reserved_pages": self.fragment_source_reserved,
            "fragment_source_refs": self.fragment_source_refs,
            "active_fragment_grants": len(self.fragment_grants),
            "fragment_source_busy_count": self.fragment_source_busy_count,
            "fragment_source_busy_wait_ms": self.fragment_source_busy_wait_ms,
            "fragment_index": self.fragment_catalog.health(),
        }
