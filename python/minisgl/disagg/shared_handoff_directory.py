"""Atomic, host-local handoff ownership, separate from ordinary cache leases.

A producer reserves a whole request's credits atomically. READY pages are pinned
immediately; new grants stay STAGED until Barrier 1. Adoption transfers cleanup
responsibility to the proxy. D's independent claim survives proxy cancellation
until Barrier 2 (or verified D process death), including for temporary tails.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from uuid import uuid4

from .protocol import check_transfer_id
from .shared_dram_pool import QUARANTINED, READY, STAGED, SharedPage


@dataclass
class HandoffLease:
    transfer_id: str
    owner: str
    pages: tuple
    writes: tuple
    tail: object = None
    tail_tokens: int = 0
    ready: bool = False
    released: bool = False
    readers: set = field(default_factory=set)


class HandoffDirectoryMixin:
    HANDOFF_OPS = {
        "handoff_begin",
        "commit_and_pin",
        "handoff_adopt",
        "handoff_claim",
        "handoff_release",
        "handoff_read_done",
    }

    def _init_handoffs(self, fraction):
        if not math.isfinite(fraction) or not 0 < fraction <= 1:
            raise ValueError("handoff pin fraction must be in (0, 1]")
        self.handoff_limit = max(1, int(self.pool.manifest.capacity * fraction))
        self.handoff_reserved = self.handoff_refs = self.temporary_pages = 0
        self.handoffs = {}
        self.handoff_ids = {}

    def _handoff_ref(self, entry, delta):
        entry.refcount += delta
        self.handoff_refs += delta
        if entry.refcount < 0:
            raise RuntimeError("handoff refcount underflow")
        self._eligible(entry)

    def begin_handoff(self, transfer_id, hashes, tail_tokens, numa_id, owner):
        from .shared_dram_directory import _digest

        check_transfer_id(transfer_id)
        keys = tuple(_digest(h) for h in hashes)
        if (
            len(set(keys)) != len(keys)
            or type(tail_tokens) is not int
            or not 0 <= tail_tokens < self.pool.manifest.page_size
            or numa_id not in self.free
            or not owner
        ):
            raise ValueError("invalid shared-pool handoff request")
        size = len(keys) + bool(tail_tokens)
        if not size or size > self.handoff_limit:
            raise ValueError("request exceeds handoff pin watermark; enlarge the shared pool")
        with self.lock:
            if transfer_id in self.handoff_ids:
                raise ValueError("duplicate shared-pool handoff")
            if self.handoff_reserved + size > self.handoff_limit:
                return {"status": "busy"}
            existing = [self.entries.get(key) for key in keys]
            if any(e is not None and e.state != READY for e in existing):
                return {"status": "busy"}
            pinned, grants, pages, tail = [], [], [], None
            try:
                # Pin every reusable page before any eviction/allocation.
                for entry in existing:
                    if entry is not None:
                        self._touch(entry)
                        self._handoff_ref(entry, 1)
                        pinned.append(entry)
                for key, entry in zip(keys, existing, strict=True):
                    if entry is None:
                        result = self.allocate_write(key, numa_id, owner)
                        if result["status"] != "allocated":
                            return {"status": "busy"}
                        page = SharedPage.from_object(result["page"])
                        entry = self.slots[page.numa_id, page.slot_id]
                        grants.append(entry)
                    pages.append(entry)
                if tail_tokens:
                    # Reuse the same physical allocator, but never publish/index this key.
                    key = hashlib.sha256(("temporary-tail:" + transfer_id).encode()).hexdigest()
                    tail = self._allocate_entry(key, numa_id, owner, temporary=True)
                    if tail is None:
                        return {"status": "busy"}
                    grants.append(tail)
                    self.temporary_pages += 1
                token = uuid4().hex
                record = HandoffLease(
                    transfer_id, owner, tuple(pages), tuple(grants), tail, tail_tokens
                )
                self.handoffs[token] = record
                self.handoff_ids[transfer_id] = token
                self.handoff_reserved += size
                result = {
                    "status": "allocated",
                    "handoff_pin_token": token,
                    "pages": [e.page.to_object() for e in pages],
                    "write_indices": [i for i, e in enumerate(existing) if e is None],
                    "tail": tail.page.to_object() if tail else None,
                }
                pinned = grants = []  # Ownership moves to the record only on success.
                return result
            finally:
                for entry in pinned:
                    self._handoff_ref(entry, -1)
                for entry in grants:
                    self._drop(entry)  # No payload DMA has started yet.
                    self.temporary_pages -= bool(entry.temporary)

    def commit_and_pin(self, token, owner):
        with self.lock:
            record = self.handoffs.get(token)
            if record is None or record.owner != owner or record.released:
                raise ValueError("handoff write grant belongs to another owner")
            if record.ready:
                return True
            for entry in record.writes:
                p = entry.page
                self._entry(p.numa_id, p.slot_id, p.generation, p.page_hash)
                if entry.state not in (STAGED, QUARANTINED):
                    raise ValueError("handoff write is not staged")
            # One directory lock covers publication AND the first reader reference.
            for entry in record.writes:
                self._state(entry, READY)
                self._handoff_ref(entry, 1)
                if not entry.temporary:
                    self._publish(entry.page.page_hash, entry.page)
                self.stats["commits"] += 1
            record.ready = True
            return True

    def adopt_handoff(self, token, owner):
        with self.lock:
            record = self.handoffs.get(token)
            if record is None or not record.ready or record.released or record.readers:
                raise ValueError("handoff is not available for adoption")
            # The unguessable token is a host-local capability. Replay is idempotent.
            record.owner = owner
            return True

    def claim_handoff(self, token, owner, transfer_id, pages, tail):
        with self.lock:
            record = self.handoffs.get(token)
            if (
                record is None
                or record.released
                or not record.ready
                or record.transfer_id != transfer_id
                or pages != [e.page.to_object() for e in record.pages]
                or tail != (record.tail.page.to_object() if record.tail else None)
            ):
                raise ValueError("stale or incompatible shared-pool handoff")
            entries = (*record.pages, *((record.tail,) if record.tail else ()))
            for entry in entries:
                p = entry.page
                if self.pool.header(p.numa_id, p.slot_id) != (p.generation, READY):
                    raise ValueError("shared-pool handoff generation/READY check failed")
            if owner not in record.readers:
                record.readers.add(owner)
                for entry in entries:
                    self._handoff_ref(entry, 1)
            return True

    def _finish_handoff(self, token, record):
        if not record.released or record.readers:
            return
        if record.tail is not None:
            self._drop(record.tail)
            self.temporary_pages -= 1
        self.handoff_reserved -= len(record.pages) + bool(record.tail)
        del self.handoffs[token]
        self.handoff_ids.pop(record.transfer_id, None)

    def release_handoff(self, token, owner):
        with self.lock:
            record = self.handoffs.get(token)
            if record is None or record.owner != owner or record.released:
                return True  # Replays / late producer cancellation cannot revoke adoption.
            record.released = True
            for entry in (*record.pages, *((record.tail,) if record.tail else ())):
                if entry.state == READY:
                    self._handoff_ref(entry, -1)
                elif not entry.temporary:
                    self._drop(entry)  # Caller fenced all producer DMA before abort.
            self._finish_handoff(token, record)
            return True

    def read_handoff_done(self, token, owner):
        with self.lock:
            record = self.handoffs.get(token)
            if record is None or owner not in record.readers:
                return True
            record.readers.remove(owner)
            for entry in (*record.pages, *((record.tail,) if record.tail else ())):
                self._handoff_ref(entry, -1)
            # Barrier 2 transfers ownership to D's GPU pages. Drop the proxy's
            # reference now, rather than retaining DRAM pins throughout decode.
            if record.released:
                self._finish_handoff(token, record)
            else:
                self.release_handoff(token, record.owner)
            return True

    def _disconnect_handoffs(self, owner, *, drained):
        if not drained:
            for record in self.handoffs.values():
                if record.owner == owner and not record.ready:
                    for entry in record.writes:
                        if entry.state == STAGED:
                            self._state(entry, QUARANTINED)
            return  # Socket loss is not a GPU fence.
        for token, record in list(self.handoffs.items()):
            self.read_handoff_done(token, owner)
            self.release_handoff(token, owner)

    def handoff_rpc(self, owner, msg):
        op = msg["op"]
        if op == "handoff_begin":
            return self.begin_handoff(
                msg["transfer_id"],
                msg["hashes"],
                msg["tail_tokens"],
                msg["preferred_numa_id"],
                owner,
            )
        token = msg["handoff_pin_token"]
        if not isinstance(token, str) or len(token) != 32:
            raise ValueError("invalid handoff pin token")
        if op == "handoff_claim":
            return self.claim_handoff(token, owner, msg["transfer_id"], msg["pages"], msg["tail"])
        method = {
            "commit_and_pin": self.commit_and_pin,
            "handoff_adopt": self.adopt_handoff,
            "handoff_release": self.release_handoff,
            "handoff_read_done": self.read_handoff_done,
        }[op]
        return method(token, owner)
