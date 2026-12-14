"""Reserve no D resources until P has published a pinned shared-pool descriptor."""

from __future__ import annotations

import time
from contextlib import nullcontext

import torch
from minisgl.core import Req, SamplingParams
from minisgl.scheduler.utils import PendingReq

from .control import StartRequest
from .pool_handoff_copy import PoolCopyTask, copy_payload_accounting
from .pool_handoff_protocol import HandoffDescriptor, HandoffDescriptorV2, parse_handoff_descriptor
from .recompute_protocol import RECOMPUTE_PREFILL_OP
from .recompute_service import RecomputeServiceMixin
from .protocol import check_transfer_id
from .shared_dram_pool import SharedPage
from .transfer import TransferBackendUnavailable, TransferCapacityError


class PoolHandoffServiceMixin(RecomputeServiceMixin):
    def _pool_rpc(self, ctx, op, **data):
        ctx.pool_rpc_op = op
        ctx.pool_future = self.dram_pool.submit(self.dram_pool.client.call, op, **data)

    def _pool_start(self, session, message):
        from .service import RequestContext

        descriptor = None
        policy = None
        private_accurate = False
        if self.is_prefill:
            if message.get("op") == RECOMPUTE_PREFILL_OP:
                if set(message) != {"op", "request", "policy"}:
                    raise ValueError("invalid selective recompute request")
                policy = self._check_recompute_request(message["policy"])
            elif set(message) == {"op", "request"} and message["op"] == "prefill_private_to_shared_pool":
                if not self.recompute_enabled:
                    raise ValueError("private accurate Prefill requires v2 capabilities")
                private_accurate = True
            elif set(message) != {"op", "request"} or message["op"] != "prefill_to_shared_pool":
                raise ValueError("shared-pool Prefill requires prefill_to_shared_pool")
            request = StartRequest.from_object(message["request"])
            attempt = request.transfer_id
        else:
            if (
                set(message) != {"op", "descriptor", "attempt_id"}
                or message["op"] != "admit_from_shared_pool"
            ):
                raise ValueError("shared-pool Decode requires admit_from_shared_pool")
            descriptor = parse_handoff_descriptor(message["descriptor"])
            if descriptor.version == 2:
                if not self.recompute_enabled:
                    raise ValueError("v2 shared-pool Decode is disabled")
            request, attempt = descriptor.request, message["attempt_id"]
            check_transfer_id(attempt)
            if (
                descriptor.layout != self.s.layout
                or descriptor.host_id != self.shared_manifest.host_id
                or descriptor.pool != self.shared_manifest.name
                or descriptor.domain_id != self.shared_spec.domain_id
                or descriptor.eos_token_id != self.s.eos_token_id
                or descriptor.first_token_id >= self.s.vocab_size
                or not descriptor.remaining_tokens
            ):
                raise ValueError("incompatible shared-pool model/host/handoff")
        self.s._validate_request(request.prompt_ids, request.max_tokens)
        if session.request_id is not None and session.request_id != attempt:
            raise ValueError("admission attempt does not match request channel")
        if request.transfer_id in self.recent:
            raise ValueError("duplicate shared-pool request")
        if (
            len(self.contexts) >= self.queue_limit
            or sum(len(c.request.prompt_ids) + c.request.max_tokens for c in self.contexts.values())
            + len(request.prompt_ids)
            + request.max_tokens
            > self.token_limit
        ):
            raise TransferCapacityError("worker request or token admission budget is busy")
        ctx = RequestContext(
            session, request, self.next_uid, "pool_hash" if self.is_prefill else "pool_claim"
        )
        self.next_uid += 1
        ctx.pool_future = ctx.pool_task = ctx.pool_token = None
        ctx.pool_claimed = False
        ctx.pool_metrics = {}
        ctx.pool_copy_payloads = {}
        ctx.recompute_policy = policy
        ctx.fragment_grant = ctx.fragment_release = None
        ctx.recompute_diagnostics = {"version": 1}
        if private_accurate:
            ctx.cache_policy = "REQUEST_ONLY"
            ctx.recompute_diagnostics["metrics"] = {"accurate_full_prefill_tokens": len(request.prompt_ids)}
        if descriptor is not None and descriptor.version == 2:
            ctx.cache_policy = descriptor.cache_policy
        self.contexts[session], self.by_uid[ctx.uid] = ctx, ctx
        if self.is_prefill:
            self.recent.append(request.transfer_id)
            ctx.dram = self.dram_controller.begin(request, cancelled=session.cancelled)
            ctx.pool_retry_at = 0.0
            if policy is not None:
                if len(request.prompt_ids) > min(8192, self.s.prefill_budget):
                    self._recompute_fallback(ctx, "whole_prompt_budget")
                else:
                    self._pool_rpc(ctx, "fragment_lookup", fragment_version=1,
                        tokens=list(request.prompt_ids), domain_id=self.shared_spec.domain_id,
                        exact_prefix_length=0, preferred_numa_id=self.numa_id)
                    ctx.phase = "pool_fragment_lookup"
        else:
            try:
                # Radix matching/locking prices ONLY the missing private/output pages.
                if ctx.cache_policy == "REQUEST_ONLY":
                    self._reserve_pages(ctx, reuse_prefix=False)
                else:
                    self._reserve_pages(ctx)
            except BaseException:
                self.contexts.pop(session)
                self.by_uid.pop(ctx.uid)
                raise  # Busy attempts never enter recent: the proxy may retry.
            self.recent.append(request.transfer_id)
            ctx.pool_descriptor = descriptor
            ctx.pool_token = descriptor.handoff_pin_token
            ctx.pool_install_started = time.monotonic()
            ctx.dram = self.dram_controller.begin(request, decode=True, cancelled=session.cancelled)
            if descriptor.version == 2:
                self._pool_rpc(ctx, "handoff_claim_v2", descriptor=descriptor.to_object())
            else:
                self._pool_rpc(ctx, "handoff_claim", handoff_pin_token=ctx.pool_token,
                    transfer_id=request.transfer_id, pages=[p.to_object() for p in descriptor.pages],
                    tail=descriptor.tail.to_object() if descriptor.tail else None)
            session.emit({"status": "admitted", "transfer_id": request.transfer_id})

    def _pool_collect(self, ctx):
        future = ctx.pool_future
        if future is None or not future.done():
            return False
        try:
            result = future.result()
        except ValueError:
            ctx.pool_future = None  # A definitive rejection created no new ownership.
            raise
        except Exception as exc:
            raise TransferBackendUnavailable(
                "shared handoff metadata ownership is unknown"
            ) from exc
        ctx.pool_future = None
        if ctx.pool_rpc_op in ("handoff_begin", "handoff_begin_private", "recompute_begin") and result["status"] == "allocated":
            ctx.pool_plan = result
            ctx.pool_token = result["handoff_pin_token"]
            if ctx.pool_rpc_op == "recompute_begin":
                ctx.fragment_grant = result["grant_id"]
        elif ctx.pool_rpc_op in ("handoff_claim", "handoff_claim_v2"):
            ctx.pool_claimed = True
        elif ctx.pool_rpc_op == "handoff_read_done":
            ctx.pool_claimed = False
            ctx.pool_token = None
        elif ctx.pool_rpc_op == "handoff_release":
            ctx.pool_token = None
        return result

    def _pool_prefill_row(self, ctx):
        s, p = self.s, self.s.layout.page_size
        if ctx.req is None:
            if ctx.cache_policy == "EXACT":
                handle = s.cache_manager.match_req(
                    PendingReq(
                        ctx.uid,
                        torch.tensor(ctx.request.prompt_ids, dtype=torch.int32),
                        SamplingParams(max_tokens=1, ignore_eos=True),
                    )
                ).cuda_handle
            else:
                handle = s.cache_manager.prefix_cache.match_prefix(
                    torch.empty(0, dtype=torch.int32)).cuda_handle
            s.cache_manager.lock(handle)
            h = handle.cached_len
            future = sum(
                max(0, self._aligned(len(c.request.prompt_ids) + 1) - self._aligned(c.allocated))
                for c in self.contexts.values()
                if c.req is not None
            )
            needed = self._aligned(len(ctx.request.prompt_ids) + 1) - h
            if (
                not s.table_manager.available_size
                or needed + future > s.cache_manager.available_size
            ):
                s.cache_manager.unlock(handle)
                return False
            row = None
            try:
                row = s.table_manager.allocate()
                if h:
                    s.engine.page_table[row, :h] = handle.get_matched_indices()
                ctx.req = Req(
                    torch.tensor(ctx.request.prompt_ids, dtype=torch.int32),
                    row,
                    h,
                    1,
                    ctx.uid,
                    SamplingParams(max_tokens=1, ignore_eos=True),
                    handle,
                    cache_policy=ctx.cache_policy,
                )
                ctx.allocated = ctx.restore_ready_len = h
            except BaseException:
                s.cache_manager.unlock(handle)
                if row is not None:
                    s.table_manager.free(row)
                raise
        end = 0
        missing = set(ctx.pool_plan["write_indices"])
        limit = (len(ctx.request.prompt_ids) - 1) // p
        while end < limit and end not in missing:
            end += 1
        end = max(ctx.restore_ready_len, end * p)
        start = ctx.restore_ready_len
        if end > start:
            s.cache_manager.reserve_import(ctx.req.table_idx, end - start, start=start)
            ctx.allocated = ctx.restore_ready_len = end
            pages = [SharedPage.from_object(v) for v in ctx.pool_plan["pages"]]
            items = tuple((pages[i], i * p, p) for i in range(start // p, end // p))
            ctx.pool_task = PoolCopyTask(self.dram_controller, ctx.req.table_idx, items)
            self.dram_controller.stats["restored_tokens"] += end - start
            ctx.phase = "pool_restore"
        else:
            self._dram_enqueue_prefill(ctx)
        return True

    def _pool_prefill_result(self, ctx, token):
        ctx.success = True
        ctx.pool_first_token = token
        now = time.monotonic()
        ctx.pool_metrics["t_p_prefill"] = now - ctx.enqueued_at
        ctx.pool_d2h_started = now
        plan, p = ctx.pool_plan, self.s.layout.page_size
        pages = [SharedPage.from_object(v) for v in plan["pages"]]
        items = [(pages[i], i * p, p) for i in plan["write_indices"]]
        tail = len(ctx.request.prompt_ids) % p
        if tail:
            items.append((SharedPage.from_object(plan["tail"]), len(pages) * p, tail))
        ctx.pool_task = PoolCopyTask(
            self.dram_controller, ctx.req.table_idx, tuple(items), write=True
        )
        ctx.phase = "pool_writing"

    def _pool_install(self, ctx):
        descriptor, p = ctx.pool_descriptor, self.s.layout.page_size
        start = ctx.decode_prefix_len
        items = [(page, i * p, p) for i, page in enumerate(descriptor.pages) if i * p >= start]
        if descriptor.tail is not None:
            items.append((descriptor.tail, len(descriptor.pages) * p, descriptor.tail_tokens))
        ctx.req.input_ids[-1] = descriptor.first_token_id
        ctx.pool_task = PoolCopyTask(self.dram_controller, ctx.req.table_idx, tuple(items))
        ctx.phase = "pool_loading"

    def _pool_progress_context(self, ctx):
        now = time.monotonic()
        if ctx.phase.startswith("pool_") and now - ctx.enqueued_at > self.timeout:
            raise TimeoutError("shared-pool worker handoff deadline expired")
        if ctx.pool_task is not None:
            ctx.pool_task.progress()
            if not ctx.pool_task.done:
                return
            if ctx.pool_task.error is not None:
                raise ctx.pool_task.error
        self._fragment_release_progress(ctx)
        if ctx.phase.startswith("pool_fragment_") or ctx.phase in ("pool_recompute_row", "pool_recompute_ready", "pool_recompute_computing"):
            self._recompute_progress_context(ctx)
            return
        if ctx.phase == "pool_hash":
            if ctx.dram.terminal:
                if now >= ctx.pool_retry_at:
                    ctx.dram = self.dram_controller.begin(
                        ctx.request, cancelled=ctx.session.cancelled
                    )
                    ctx.pool_retry_at = now + 0.01
                return
            prepared = self.dram_controller.prepared(ctx.dram)
            if prepared is not None and now >= ctx.pool_retry_at:
                if ctx.cache_policy == "REQUEST_ONLY":
                    self._pool_rpc(ctx, "handoff_begin_private", transfer_id=ctx.request.transfer_id,
                        tokens=list(ctx.request.prompt_ids), preferred_numa_id=self.numa_id)
                else:
                    self._pool_rpc(
                        ctx,
                        "handoff_begin",
                        transfer_id=ctx.request.transfer_id,
                        hashes=[h.hex() for h in prepared.digests()],
                        tail_tokens=len(ctx.request.prompt_ids) % self.s.layout.page_size,
                        preferred_numa_id=self.numa_id,
                    )
                ctx.phase = "pool_allocating"
        elif ctx.phase == "pool_allocating":
            result = self._pool_collect(ctx)
            if result is not False:
                if result["status"] == "busy":
                    ctx.phase, ctx.pool_retry_at = "pool_hash", now + 0.01
                else:
                    ctx.phase = "pool_row"
        elif ctx.phase == "pool_row":
            self._pool_prefill_row(ctx)
        elif ctx.phase == "pool_restore":
            if self.recompute_enabled:
                ctx.pool_copy_payloads["exact_prefix_restore"] = copy_payload_accounting(
                    ctx.pool_task.items, self.s.layout.bytes_per_token, self.numa_id)
            ctx.pool_task = None
            self._dram_enqueue_prefill(ctx)
        elif ctx.phase == "pool_writing":
            if self.recompute_enabled:
                ctx.pool_copy_payloads["prefill_offload"] = copy_payload_accounting(
                    ctx.pool_task.items, self.s.layout.bytes_per_token, self.numa_id)
            self.dram_controller.stats["offloaded_tokens"] += sum(i[2] for i in ctx.pool_task.items)
            ctx.pool_task = None  # Barrier 1: every D2H batch event has completed.
            self._pool_rpc(ctx, "commit_and_pin", handoff_pin_token=ctx.pool_token)
            ctx.phase = "pool_committing"
        elif ctx.phase == "pool_committing" and self._pool_collect(ctx) is not False:
            ctx.pool_metrics["t_p_d2h_commit"] = time.monotonic() - ctx.pool_d2h_started
            if self.recompute_enabled and ctx.cache_policy == "EXACT" and len(ctx.request.prompt_ids) <= 8192:
                self._pool_rpc(ctx, "fragment_register", fragment_version=1,
                    source_id=ctx.request.transfer_id, tokens=list(ctx.request.prompt_ids),
                    pages=ctx.pool_plan["pages"], domain_id=self.shared_spec.domain_id, cache_policy="EXACT")
                ctx.phase = "pool_registering"
            else:
                self._pool_emit_descriptor(ctx)
        elif ctx.phase == "pool_registering" and self._pool_collect(ctx) is not False:
            self._pool_emit_descriptor(ctx)
        elif ctx.phase == "pool_claim" and self._pool_collect(ctx) is not False:
            self._pool_install(ctx)
        elif ctx.phase == "pool_loading":
            if self.recompute_enabled:
                ctx.pool_copy_payloads["decode_install"] = copy_payload_accounting(
                    ctx.pool_task.items, self.s.layout.bytes_per_token, self.numa_id)
            self._pool_finish_loading(ctx)
        elif ctx.phase == "pool_input_fence" and self._installation_ready(ctx):
            ctx.install_event = None
            ctx.pool_metrics["t_d_h2d_install"] = time.monotonic() - ctx.pool_install_started
            self._pool_rpc(ctx, "handoff_read_done", handoff_pin_token=ctx.pool_token)
            ctx.phase = "pool_releasing"
        elif ctx.phase == "pool_releasing" and self._pool_collect(ctx) is not False:
            if self.decode_radix_cache and ctx.cache_policy == "EXACT":
                try:
                    self.s.cache_manager.cache_req(ctx.req, finished=False, rebind=True)
                except Exception as exc:
                    raise TransferBackendUnavailable("cannot publish shared-pool D Radix pages safely") from exc
            self.stats["received_kv_tokens"] += ctx.transfer_tokens
            self.stats["decode_cache_hit_tokens"] += ctx.decode_prefix_len
            self.stats["decode_cache_hit_requests"] += bool(ctx.decode_prefix_len)
            self.s.decode_manager.filter_reqs([ctx.req])
            ctx.phase, ctx.pool_decode_started = "decode", time.monotonic()
            reply = {"status": "installed", "transfer_id": ctx.request.transfer_id,
                     "timings": dict(ctx.pool_metrics)}
            if self.recompute_enabled:
                reply["copy_payloads"] = dict(ctx.pool_copy_payloads)
            ctx.session.emit(reply)

    def _pool_emit_descriptor(self, ctx):
        plan = ctx.pool_plan
        descriptor = HandoffDescriptor(
            ctx.request,
            self.s.layout,
            ctx.pool_first_token,
            self.s.eos_token_id,
            tuple(SharedPage.from_object(p) for p in plan["pages"]),
            SharedPage.from_object(plan["tail"]) if plan["tail"] else None,
            len(ctx.request.prompt_ids) % self.s.layout.page_size,
            ctx.pool_token,
            self.shared_manifest.host_id,
            self.shared_manifest.name,
            self.shared_spec.domain_id,
            dict(ctx.pool_metrics),
        )
        if ctx.cache_policy == "REQUEST_ONLY":
            descriptor = HandoffDescriptorV2(**{
                **descriptor.__dict__, "version": 2, "cache_policy": "REQUEST_ONLY",
                "page_kinds": tuple(plan["page_kinds"]), "recompute_policy_version": 1,
                "diagnostics": ctx.recompute_diagnostics})
        ctx.phase = "pool_wait_adopt"
        self._free_pages(ctx)
        reply = {"status": "pool_handoff", "descriptor": descriptor.to_object()}
        if self.recompute_enabled:
            # Optional observation envelope: strict v1/v2 descriptor fields stay unchanged.
            reply.update(copy_payloads=dict(ctx.pool_copy_payloads),
                         recompute_diagnostics=ctx.recompute_diagnostics)
        ctx.session.emit(reply)

    def _pool_finish_loading(self, ctx):
        self.dram_controller.stats["restored_tokens"] += ctx.transfer_tokens
        ctx.pool_task = None
        stream = self.dram_controller.restore_stream
        ctx.phase = "pool_input_fence"
        try:
            with torch.cuda.stream(stream) if stream is not None else nullcontext():
                self.s.token_pool[ctx.req.table_idx, : ctx.req.device_len] = (
                    ctx.req.input_ids.to(self.s.device, non_blocking=stream is not None)
                )
        finally:
            if stream is not None:
                try:
                    ctx.install_event = torch.cuda.Event()
                    ctx.install_event.record(stream)
                except Exception as exc:
                    raise TransferBackendUnavailable(
                        "cannot fence shared-pool token installation"
                    ) from exc

    def _pool_progress(self, *, compute_pending=False):
        for ctx in list(self.contexts.values()):
            if not hasattr(ctx, "pool_future"):
                continue
            # An established release has its own source-H2D completion fence.
            # Keep retrying that RPC even after cancellation while a shared
            # forward event still protects this request's private GPU pages.
            self._fragment_release_progress(ctx)
            if ctx.session.cancelled.is_set():
                continue
            if compute_pending and ctx.phase in ("pool_hash", "pool_allocating", "pool_row", "pool_recompute_row", "pool_recompute_ready"):
                continue  # New P rows/requests remain owned by the outer service step.
            try:
                self._pool_progress_context(ctx)
            except TransferBackendUnavailable:
                raise
            except Exception as exc:
                self._fail(ctx.session, exc)

    def _pool_can_free(self, ctx):
        if ctx.pool_future is not None and self._pool_collect(ctx) is False:
            return False
        task = ctx.pool_task
        if task is not None:
            if ctx.session.cancelled.is_set():
                task.cancel()
            task.progress()
            if not task.done:
                return False
            ctx.pool_task = None
        if ctx.install_event is not None and not self._installation_ready(ctx):
            return False
        if not self._fragment_can_free(ctx):
            return False
        if ctx.session.cancelled.is_set() and ctx.pool_token is not None:
            op = "handoff_read_done" if ctx.pool_claimed else "handoff_release"
            self._pool_rpc(ctx, op, handoff_pin_token=ctx.pool_token)
            return False
        return True
