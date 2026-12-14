"""Opt-in whole-prompt fusion batches on the existing shared-pool service.

GPU pages are reserved exactly once and remain request-private. The CUDA driver
restores one future layer while the current layer computes. Source grants use
the transfer completion fence. Exact and fused batches share one Engine owner.
"""

from __future__ import annotations

import time

import torch
from minisgl.core import Batch, Req, SamplingParams
from minisgl.recompute.config import RecomputeConfig
from minisgl.recompute.executor import selected_count
from minisgl.recompute.reference import build_plan

from .fragment_copy import FragmentReadRelease
from .pool_handoff_copy import PoolCopyTask, copy_payload_accounting
from .pool_handoff_protocol import HandoffCapabilities, require_recompute_capabilities
from .recompute_protocol import RecomputeRequestPolicy
from .recompute_pipeline import LayeredKVRestore
from .shared_dram_pool import SharedPage
from .transfer import TransferBackendUnavailable, TransferCapacityError


class _CompletedRead:
    """Immutable fence proof captured after PoolCopyTask observes completion."""

    def query(self):
        return True


class RecomputeServiceMixin:
    def _init_pool_recompute(self, config):
        self.recompute_enabled = config.get("selective_recompute", False)
        if type(self.recompute_enabled) is not bool:
            raise ValueError("selective_recompute must be boolean")
        self.recompute_profile_enabled = config.get("recompute_profile", False)
        if (type(self.recompute_profile_enabled) is not bool
                or (self.recompute_profile_enabled and not self.recompute_enabled)):
            raise ValueError("recompute profiling requires enabled selective recompute")
        self.device_identity = {"type": self.s.device.type, "index": self.s.device.index,
                                "name": str(self.s.device), "uuid": None}
        if self.recompute_enabled and self.s.device.type == "cuda":
            properties = torch.cuda.get_device_properties(self.s.device)
            self.device_identity.update(name=properties.name,
                uuid=str(properties.uuid) if getattr(properties, "uuid", None) is not None else None)
        self.recompute_workspace_bytes = config.get("recompute_workspace_bytes", 0)
        maximum = config.get("recompute_max_batch_size", 4)
        budget = config.get("recompute_batch_tokens", 0)
        if type(maximum) is not int or maximum < 1 or type(budget) is not int or budget < 0:
            raise ValueError("recompute batch request/token limits must be bounded positive integers")
        self.recompute_max_batch_size = maximum
        self.recompute_batch_tokens = min(self.s.prefill_budget, budget or self.s.prefill_budget)
        self._recompute_batch_sequence = 0
        self._prefill_turn = "accurate"
        self.recompute_capabilities = HandoffCapabilities.for_recompute(self.recompute_enabled)
        if self.recompute_enabled:
            if not self.pool_handoff or self.s.layout.page_size != 16:
                raise ValueError("selective recompute requires a 16-token shared-pool handoff")
            require_recompute_capabilities(
                self.recompute_capabilities, self.dram_pool.client.call("handoff_capabilities")
            )
            if self.is_prefill and not callable(getattr(self.s, "recompute_forward", None)):
                raise ValueError("selective recompute executor is unavailable")

    def _check_recompute_request(self, value):
        if not self.recompute_enabled:
            raise ValueError("selective recompute is disabled")
        require_recompute_capabilities(self.recompute_capabilities)
        return RecomputeRequestPolicy.from_object(value)

    def _fragment_collect(self, ctx):
        result = self._pool_collect(ctx)
        return result

    def _recompute_fallback(self, ctx, reason):
        # This is only allowed before any source grant/GPU work is created.
        if getattr(ctx, "fragment_grant", None) is not None:
            raise RuntimeError("cannot silently fall back after a fragment grant")
        ctx.recompute_policy = None
        ctx.recompute_diagnostics = {"version": 1, "fallback_reason": reason}
        if hasattr(ctx, "fragment_matches"):
            ctx.recompute_diagnostics["metrics"] = {
                "matched_tokens": sum(m.length for m in ctx.fragment_matches)}
        ctx.phase = "pool_hash"

    def _recompute_row(self, ctx):
        s, n = self.s, len(ctx.request.prompt_ids)
        future = sum(max(0, self._aligned(len(c.request.prompt_ids) + 1)
                         - self._aligned(c.allocated)) for c in self.contexts.values()
                     if c.req is not None)
        if not s.table_manager.available_size or self._aligned(n + 1) + future > s.cache_manager.available_size:
            raise TransferCapacityError("whole-prompt recompute GPU admission is busy")
        handle = s.cache_manager.prefix_cache.match_prefix(torch.empty(0, dtype=torch.int32)).cuda_handle
        s.cache_manager.lock(handle)
        row, slots = None, None
        try:
            row = s.table_manager.allocate()
            slots = s.cache_manager.reserve_import(row, n, start=0)
            req = Req(torch.tensor(ctx.request.prompt_ids, dtype=torch.int32), row, 0, 1,
                          ctx.uid, SamplingParams(max_tokens=1, ignore_eos=True), handle,
                          cache_policy="REQUEST_ONLY")
            s.token_pool[row, :n] = req.input_ids.to(s.device)
        except BaseException:
            # A partially submitted token-table copy is still GPU work.
            try:
                self._fence_failed_compute()
            except BaseException:
                ctx.req, ctx.allocated = locals().get("req"), n
                raise
            if slots is not None:
                s.cache_manager._free(slots)
            s.cache_manager.unlock(handle)
            if row is not None:
                s.table_manager.free(row)
            raise
        ctx.req, ctx.allocated = req, n
        claimed = {(p["numa_id"], p["slot_id"], p["generation"]): SharedPage.from_object(p)
                   for p in ctx.pool_plan["source_pages"]}
        items = []
        for hint, record in zip(ctx.fragment_matches, ctx.pool_plan["source_fragments"], strict=True):
            for i, page in enumerate(record["pages"]):
                items.append((claimed[page["numa_id"], page["slot_id"], page["generation"]],
                              hint.target_start + i * 16, 16))
        ctx.fragment_items = tuple(items)
        ctx.fragment_loading_started = time.monotonic()
        ctx.layered_restore = (s.device.type == "cuda"
                               and getattr(s, "recompute_driver", None) is not None)
        if ctx.layered_restore:
            ctx.recompute_ready_at = time.monotonic()
            ctx.phase = "pool_recompute_ready"
            return
        ctx.pool_task = PoolCopyTask(self.dram_controller, row, ctx.fragment_items)
        ctx.phase = "pool_fragment_loading"

    def _relocate_fragments(self, ctx):
        s = self.s
        custom = getattr(s, "recompute_relocate", None)
        if custom is not None:
            custom(ctx.req.table_idx, ctx.fragment_matches)
            return
        if s.device.type != "cuda":
            raise ValueError("CPU integration requires an explicit reference relocation adapter")
        from minisgl.recompute.runtime import rerotate_keys

        pool = s.engine.kv_cache
        for hint in ctx.fragment_matches:
            if hint.source_start == hint.target_start:
                continue
            old = torch.arange(hint.source_start, hint.source_start + hint.length, device=s.device)
            new = torch.arange(hint.target_start, hint.target_start + hint.length, device=s.device)
            slots = s.engine.page_table[ctx.req.table_idx, hint.target_start:hint.target_start + hint.length].long()
            for layer in range(s.layout.layers):
                keys = pool.k_cache(layer).flatten(0, 1)
                cache = s.engine.model.model.layers.op_list[layer].self_attn.attn.rotary._cos_sin_cache
                rotated = rerotate_keys(keys.index_select(0, slots), old, new, cache, check_positions=False)
                keys.index_copy_(0, slots, rotated)

    def _fragment_release_progress(self, ctx):
        release = getattr(ctx, "fragment_release", None)
        if release is not None and release.poll():
            release.close()
            ctx.fragment_grant = None
            ctx.fragment_release = None

    def _recompute_progress_context(self, ctx):
        self._fragment_release_progress(ctx)
        phase = ctx.phase
        if phase == "pool_fragment_lookup":
            result = self._fragment_collect(ctx)
            if result is False:
                return
            from .fragment_index import FragmentMatch

            ctx.fragment_matches = tuple(FragmentMatch.from_object(m) for m in result)
            policy = ctx.recompute_policy
            config = RecomputeConfig(enabled=True, ratio=policy.ratio, check_layer=policy.check_layer,
                                     min_hit_tokens=policy.min_hit_tokens)
            ctx.recompute_plan = build_plan(len(ctx.request.prompt_ids),
                [(m.target_start, m.target_start + m.length) for m in ctx.fragment_matches],
                config, self.s.layout.layers)
            if (not ctx.recompute_plan.enabled
                    or len(ctx.request.prompt_ids) > self.recompute_batch_tokens):
                self._recompute_fallback(ctx, ctx.recompute_plan.fallback_reason or "whole_prompt_budget")
                return
            self._pool_rpc(ctx, "recompute_begin", fragment_version=1,
                transfer_id=ctx.request.transfer_id, tokens=list(ctx.request.prompt_ids),
                matches=[m.to_object() for m in ctx.fragment_matches], exact_prefix_pages=[],
                preferred_numa_id=self.numa_id)
            ctx.phase = "pool_fragment_claiming"
        elif phase == "pool_fragment_claiming":
            try:
                result = self._fragment_collect(ctx)
            except ValueError:
                # A definitive rejected claim has created no ownership/DMA.
                self._recompute_fallback(ctx, "source_claim_rejected")
                return
            if result is False:
                return
            if result["status"] == "busy":
                ctx.fragment_retry_at = time.monotonic() + 0.01
                ctx.phase = "pool_fragment_retry"
            else:
                ctx.cache_policy = "REQUEST_ONLY"
                ctx.phase = "pool_recompute_row"
        elif phase == "pool_fragment_retry" and time.monotonic() >= ctx.fragment_retry_at:
            self._pool_rpc(ctx, "fragment_lookup", fragment_version=1, tokens=list(ctx.request.prompt_ids),
                           domain_id=self.shared_spec.domain_id, exact_prefix_length=0,
                           preferred_numa_id=self.numa_id)
            ctx.phase = "pool_fragment_lookup"
        elif phase == "pool_recompute_row":
            self._recompute_row(ctx)
        elif phase == "pool_fragment_loading":
            ctx.fragment_load_ms = (time.monotonic() - ctx.fragment_loading_started) * 1000
            if getattr(self, "recompute_enabled", False):
                ctx.pool_copy_payloads["fragment_restore"] = copy_payload_accounting(
                    ctx.pool_task.items, self.s.layout.bytes_per_token, self.numa_id)
            ctx.pool_task = None  # The PoolCopyTask completion Event was observed.
            ctx.fragment_release = FragmentReadRelease(
                self.dram_pool.client, ctx.fragment_grant, _CompletedRead(),
                resources=(ctx.pool_plan["source_pages"],), executor=self.io)
            ctx.fragment_release.poll()  # Submit before re-RoPE and forward.
            ctx.recompute_ready_at = time.monotonic()
            ctx.phase = "pool_recompute_ready"

    def _select_recompute_batch(self):
        """Choose whole requests without mutating queues or allocating pages.

        The oldest ready request anchors a common check layer. Other compatible
        requests may fill the remaining token budget; unfitting requests keep
        their original ready age for the next turn. A legacy singleton callback
        is never looped to disguise serial execution as a multi-request batch.
        """
        ready = sorted(
            (ctx for ctx in self.contexts.values()
             if ctx.phase == "pool_recompute_ready" and not ctx.session.cancelled.is_set()),
            key=lambda ctx: (ctx.recompute_ready_at, ctx.enqueued_at, ctx.uid),
        )
        if not ready:
            return ()
        maximum = self.recompute_max_batch_size
        if not callable(getattr(self.s, "recompute_forward_batch", None)):
            maximum = 1
        budget = min(self.recompute_batch_tokens, self.s.prefill_budget)
        check_layer = ready[0].recompute_plan.check_layer
        selected, tokens = [], 0
        for ctx in ready:
            if ctx.recompute_plan.check_layer != check_layer:
                continue
            count = len(ctx.request.prompt_ids)
            if count + tokens > budget:
                continue
            selected.append(ctx)
            tokens += count
            if len(selected) == maximum:
                break
        if not selected:
            return ()
        full = len(selected) == maximum or tokens == budget
        if not full and time.monotonic() - selected[0].recompute_ready_at < self.batch_wait:
            return ()
        return tuple(selected)

    def _recompute_prefill(self):
        """Launch exactly one real fused batch, then dispatch each sampled row."""
        contexts = self._select_recompute_batch()
        if not contexts:
            return False
        pipelined = all(getattr(ctx, "layered_restore", False) for ctx in contexts)
        if pipelined and not self.dram_controller.free["read"]:
            return False
        self._recompute_batch_sequence += 1
        sequence = self._recompute_batch_sequence
        requests = [ctx.req for ctx in contexts]
        lengths = [len(ctx.request.prompt_ids) for ctx in contexts]
        total = sum(lengths)
        for ctx in contexts:
            ctx.phase = "pool_recompute_computing"
        self.stats["max_recompute_batch"] = max(self.stats.get("max_recompute_batch", 0), len(contexts))
        self.stats["recompute_batch_count"] = self.stats.get("recompute_batch_count", 0) + 1
        self.stats["recompute_requests"] = self.stats.get("recompute_requests", 0) + len(contexts)
        self.stats["recompute_batch_tokens"] = self.stats.get("recompute_batch_tokens", 0) + total
        forward_started = time.monotonic()
        pipeline = None
        try:
            if pipelined:
                pipeline = LayeredKVRestore(self.dram_controller, contexts,
                                            profile=self.recompute_profile_enabled)
                for ctx in contexts:
                    ctx.pool_task = pipeline
                    ctx.fragment_release = FragmentReadRelease(
                        self.dram_pool.client, ctx.fragment_grant, pipeline,
                        resources=(pipeline, ctx.pool_plan["source_pages"]), executor=self.io)
            else:
                for ctx in contexts:
                    self._relocate_fragments(ctx)
            batch = Batch(requests, "prefill")
            batch.padded_reqs = list(requests)
            batch.input_ids = torch.cat([req.input_ids for req in requests]).to(self.s.device)
            batch.positions = torch.cat([
                torch.arange(n, dtype=torch.int32, device=self.s.device) for n in lengths
            ])
            batch.out_loc = torch.cat([
                self.s.engine.page_table[req.table_idx, :n]
                for req, n in zip(requests, lengths, strict=True)
            ])
            plans = tuple(ctx.recompute_plan for ctx in contexts)
            callback = getattr(self.s, "recompute_forward_batch", None)
            loader_args = {"layer_loader": pipeline} if pipeline is not None else {}
            output = (callback(batch, plans, **loader_args) if callable(callback)
                      else self.s.recompute_forward(batch, plans[0], **loader_args))
            if pipeline is not None:
                pipeline.seal()
            self._wait_compute(output.copy_done_event)
            driver = getattr(self.s, "recompute_driver", None)
            profile = (driver.collect_profile(output.copy_done_event)
                       if driver is not None else {"timings": {}, "metrics": {}})
            if pipeline is not None:
                pipeline.progress()
                observations = pipeline.collect_profile()
                profile["timings"].update(observations["timings"])
                profile["metrics"].update(observations["metrics"])
                loaded_token_bytes = self.s.layout.bytes_per_token * (
                    pipeline.layers - pipeline.check_layer) // pipeline.layers
                for ctx in contexts:
                    ctx.pool_copy_payloads["fragment_restore"] = copy_payload_accounting(
                        ctx.fragment_items, loaded_token_bytes, self.numa_id)
                    ctx.pool_task = None
        except TransferBackendUnavailable:
            raise
        except Exception as exc:
            if pipeline is not None:
                pipeline.seal()
            self._fence_failed_compute()
            for ctx in contexts:
                ctx.success = False
                self._fail(ctx.session, exc)
            return True
        elapsed = (time.monotonic() - forward_started) * 1000
        for i, (ctx, req) in enumerate(zip(contexts, requests, strict=True)):
            self.s.decode_manager.remove_req(req)
            if ctx.session.cancelled.is_set():
                self._cancel(ctx)
                continue
            ctx.recompute_diagnostics = {"version": 1, "metrics": {
                "matched_tokens": len(ctx.recompute_plan.reused_positions),
                "selected_tokens": selected_count(ctx.recompute_plan),
                "relocated_matches": sum(m.source_start != m.target_start for m in ctx.fragment_matches),
                "ratio": ctx.recompute_policy.ratio, "batch_sequence": sequence,
                "batch_size": len(contexts), "batch_tokens": total,
                **profile["metrics"]}, "timings": {
                **({} if pipeline is not None else {"source_restore_ms": ctx.fragment_load_ms}),
                "relocate_forward_sample_ms": elapsed,
                "ready_wait_ms": max(0.0, (forward_started - ctx.recompute_ready_at) * 1000),
                **profile["timings"]}}
            try:
                self._prefill_result(ctx, req, output.next_tokens_cpu[i:i + 1])
            except TransferBackendUnavailable:
                raise
            except Exception as exc:
                self._fence_failed_compute()
                ctx.success = False
                self._fail(ctx.session, exc)
        return True

    def _schedule_prefill(self):
        """Alternate successful accurate/fusion batches when both can run."""
        first = getattr(self, "_prefill_turn", "accurate")
        kinds = (first, "recompute" if first == "accurate" else "accurate")
        for kind in kinds:
            callback = self._prefill if kind == "accurate" else self._recompute_prefill
            if callback():
                self._prefill_turn = "recompute" if kind == "accurate" else "accurate"
                return True
        return False

    def _fragment_can_free(self, ctx):
        if getattr(ctx, "fragment_grant", None) is None:
            return True
        if getattr(ctx, "fragment_release", None) is None:
            ctx.fragment_release = FragmentReadRelease(
                self.dram_pool.client, ctx.fragment_grant, _CompletedRead(), executor=self.io)
        self._fragment_release_progress(ctx)
        return ctx.fragment_grant is None
