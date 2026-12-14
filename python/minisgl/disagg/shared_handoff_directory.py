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
    cache_policy: str = "EXACT"
    page_kinds: tuple = ()
    recompute_policy_version: int = 0
    prompt_ids: tuple = ()


class HandoffDirectoryMixin:
    HANDOFF_OPS = {
        "handoff_begin",
        "handoff_begin_private",
        "commit_and_pin",
        "handoff_adopt",
        "handoff_claim",
        "handoff_release",
        "handoff_read_done",
        "handoff_claim_v2",
        "handoff_capabilities",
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

    def begin_private_handoff(self, transfer_id, tokens, numa_id, owner):
        """Reserve fresh, unindexed KV for a full accurate reference forward."""
        if not self.fragment_config.enabled:
            raise ValueError("private accurate handoff requires v2 capabilities")
        self._fragment_owner(owner)
        ids = self._fragment_tokens(tokens)
        domain = self._fragment_domain(self.domain_id)
        return self.begin_handoff(transfer_id, self._fragment_hashes(ids, domain),
            len(ids) % self.pool.manifest.page_size, numa_id, owner, private_tokens=ids)

    def begin_handoff(self, transfer_id, hashes, tail_tokens, numa_id, owner, *,
                      private_tokens=()):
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
            if self.handoff_reserved + size + self.fragment_source_reserved > self.handoff_limit:
                if self.handoff_reserved + size <= self.handoff_limit:
                    self._fragment_source_busy(owner, transfer_id)
                else:
                    self._fragment_wait_end(owner, transfer_id)
                return {"status": "busy"}
            self._fragment_wait_end(owner, transfer_id)
            private = bool(private_tokens)
            existing = [None for _ in keys] if private else [self.entries.get(key) for key in keys]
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
                for index, (key, entry) in enumerate(zip(keys, existing, strict=True)):
                    if entry is None:
                        if private:
                            key = hashlib.sha256(f"temporary-accurate:{transfer_id}:{index}".encode()).hexdigest()
                            entry = self._allocate_entry(key, numa_id, owner, temporary=True)
                            if entry is None:
                                return {"status": "busy"}
                            self.temporary_pages += 1
                        else:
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
                    transfer_id, owner, tuple(pages), tuple(grants), tail, tail_tokens,
                    cache_policy="REQUEST_ONLY" if private else "EXACT",
                    page_kinds=("REQUEST_TEMP" if private else "EXACT_HISTORY",) * len(pages),
                    recompute_policy_version=1 if private else 0,
                    prompt_ids=tuple(private_tokens),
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
                if private:
                    result["page_kinds"] = list(record.page_kinds)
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
        """Claim legacy exact output; v1 cannot import request-only KV."""
        with self.lock:
            record = self.handoffs.get(token)
            if record is not None and record.cache_policy != "EXACT":
                raise ValueError("request-only KV requires a v2 handoff claim")
            return self._claim_handoff(token, owner, transfer_id, pages, tail)

    def handoff_capabilities(self):
        from .pool_handoff_protocol import HandoffCapabilities

        return HandoffCapabilities.for_recompute(self.fragment_config.enabled).to_object()

    def claim_handoff_v2(self, token, owner, descriptor):
        """Validate provenance against the grant before adding any D reader.

        The descriptor cannot relabel a REQUEST_TEMP page as exact, change the
        original Prompt, or claim another model/layout/pool under the same token.
        No input metadata is used to change the directory record's policy.
        """
        from dataclasses import asdict

        from .pool_handoff_protocol import HandoffDescriptorV2, require_recompute_capabilities
        from .prefix_hash import PrefixHashSpec

        require_recompute_capabilities(self.handoff_capabilities())
        if isinstance(descriptor, HandoffDescriptorV2):
            descriptor = descriptor.to_object()
        desc = HandoffDescriptorV2.from_object(descriptor)
        with self.lock:
            record = self.handoffs.get(token)
            manifest = self.pool.manifest
            domain = PrefixHashSpec.from_layout(asdict(desc.layout), manifest.cache_namespace).domain_id
            if (record is None or desc.handoff_pin_token != token
                    or desc.pool != manifest.name or desc.host_id != manifest.host_id
                    or desc.domain_id != self.domain_id or domain != self.domain_id
                    or desc.layout.page_size != manifest.page_size
                    or desc.layout.page_size * desc.layout.bytes_per_token != manifest.page_bytes
                    or desc.cache_policy != record.cache_policy
                    or desc.page_kinds != record.page_kinds
                    or desc.recompute_policy_version != record.recompute_policy_version
                    or (record.prompt_ids and desc.request.prompt_ids != record.prompt_ids)
                    or desc.tail_tokens != record.tail_tokens):
                raise ValueError("v2 handoff provenance differs from directory grant")
            actual = tuple("REQUEST_TEMP" if entry.temporary else "EXACT_HISTORY"
                           for entry in record.pages)
            if (actual != desc.page_kinds
                    or (record.tail is not None and not record.tail.temporary)):
                raise ValueError("v2 handoff page kinds differ from physical grant")
            return self._claim_handoff(
                token, owner, desc.request.transfer_id,
                [page.to_object() for page in desc.pages],
                desc.tail.to_object() if desc.tail else None,
            )

    def _claim_handoff(self, token, owner, transfer_id, pages, tail):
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
        for entry in (*record.pages, *((record.tail,) if record.tail else ())):
            if entry.temporary:
                self._drop(entry)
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
        if op == "handoff_capabilities":
            if set(msg) - {"op", "seq"}:
                raise ValueError("invalid handoff capabilities fields")
            return self.handoff_capabilities()
        if op == "handoff_claim_v2":
            if set(msg) != {"op", "seq", "descriptor"}:
                raise ValueError("invalid v2 handoff claim fields")
            descriptor = msg["descriptor"]
            if not isinstance(descriptor, dict):
                raise ValueError("invalid v2 handoff descriptor")
            return self.claim_handoff_v2(descriptor.get("handoff_pin_token"), owner, descriptor)
        if op == "handoff_begin":
            return self.begin_handoff(
                msg["transfer_id"],
                msg["hashes"],
                msg["tail_tokens"],
                msg["preferred_numa_id"],
                owner,
            )
        if op == "handoff_begin_private":
            if set(msg) != {"op", "seq", "transfer_id", "tokens", "preferred_numa_id"}:
                raise ValueError("invalid private accurate handoff fields")
            return self.begin_private_handoff(msg["transfer_id"], msg["tokens"],
                                              msg["preferred_numa_id"], owner)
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
