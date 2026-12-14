"""Proxy-owned, bounded admission waiting AFTER Prefill publishes its descriptor."""

import json
import logging
import time
from pathlib import Path
from threading import Event

from .pool_handoff_protocol import (
    parse_handoff_descriptor,
    require_recompute_capabilities,
)
from .prefix_hash import PrefixHashSpec
from .shared_dram_directory import SharedDramClient
from .shared_dram_pool import SharedDramManifest


def add_handoff_client_args(parser):
    parser.add_argument("--pd-handoff-queue-timeout", type=float, default=120.0)
    parser.add_argument("--pd-handoff-backoff-ms", type=float, default=10.0)
    parser.add_argument("--pd-handoff-queue-size", type=int)
    parser.add_argument(
        "--pd-stream-workers",
        type=int,
        help="Blocking stream workers; default=max(64, 2*max_inflight_requests)",
    )


def close_channel(channel):
    if hasattr(channel, "close"):
        channel.close()
    else:
        channel.socket.close()


def stream_shared_pool(
    request,
    p,
    identity,
    admit,
    *,
    timeout,
    queue_timeout,
    backoff,
    queue_slots,
    cancel=None,
    timings=None,
    on_prefill_done=None,
    directory=None,
    recompute_policy=None,
    force_full_prefill=False,
    prefill_capabilities=None,
    decode_capabilities=None,
    copy_payloads=None,
):
    from .client import RemoteCapacityError, response
    from .recompute_protocol import RECOMPUTE_PREFILL_OP, recompute_policy as normalize_policy

    policy = normalize_policy(recompute_policy)
    if type(force_full_prefill) is not bool or force_full_prefill and policy is not None:
        raise ValueError("full accurate Prefill requires a boolean flag and no recompute policy")
    cancelled = cancel if cancel is not None else Event()
    metrics = timings if timings is not None else {}
    manifest = SharedDramManifest.from_json(Path(identity["manifest"]).read_text())
    if (manifest.host_id, manifest.name) != (identity["host_id"], identity["pool"]):
        raise ValueError("shared-pool routing identity changed")
    spec = PrefixHashSpec(identity["spec"])
    own_directory = directory is None
    directory = directory or SharedDramClient(
        manifest, domain_id=spec.domain_id, timeout=min(5.0, timeout)
    )
    descriptor = d = None
    queued = False
    started = None
    attempts = busy = 0
    rpc_time = backoff_time = 0.0
    try:
        if policy is not None or force_full_prefill:
            # Reject an incompatible P/D pair before requesting any Prefill work.
            require_recompute_capabilities(prefill_capabilities, decode_capabilities)
            require_recompute_capabilities(directory.call("handoff_capabilities"))
            if force_full_prefill:
                p.send({"op": "prefill_private_to_shared_pool", "request": request.to_object()})
            else:
                p.send({"op": RECOMPUTE_PREFILL_OP, "request": request.to_object(),
                        "policy": policy.to_object()})
        else:
            p.send({"op": "prefill_to_shared_pool", "request": request.to_object()})
        descriptor = parse_handoff_descriptor(response(p, "pool_handoff")["descriptor"])
        if policy is None and not force_full_prefill and descriptor.version != 1:
            raise ValueError("unsolicited v2 handoff without recompute negotiation")
        if force_full_prefill and (descriptor.version != 2
                or descriptor.page_kinds != ("REQUEST_TEMP",) * len(descriptor.pages)
                or descriptor.diagnostics.get("metrics", {}).get("accurate_full_prefill_tokens")
                    != len(request.prompt_ids)):
            raise ValueError("accurate reference did not use fresh private KV")
        if (
            descriptor.request != request
            or descriptor.host_id != manifest.host_id
            or descriptor.pool != manifest.name
            or descriptor.domain_id != spec.domain_id
        ):
            raise ValueError("Prefill shared-pool descriptor belongs to another request/pool")
        metrics.update(descriptor.timings)
        directory.call("handoff_adopt", handoff_pin_token=descriptor.handoff_pin_token)
        p.send({"op": "handoff_adopted", "transfer_id": request.transfer_id})
        yield descriptor.first_token_id
        if response(p, "retired").get("transfer_id") != request.transfer_id:
            raise ValueError("incorrect shared-pool retirement acknowledgment")
        if on_prefill_done is not None:
            on_prefill_done()
        if not descriptor.remaining_tokens:
            return
        if not queue_slots.acquire(blocking=False):
            raise RemoteCapacityError("proxy shared-pool admission queue is full")
        queued = True
        started = time.monotonic()
        deadline = started + queue_timeout
        while True:
            if cancelled.is_set():
                raise InterruptedError("request cancelled in shared-pool admission queue")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("shared-pool decode admission queue timed out")
            try:
                attempts += 1
                rpc_started = time.monotonic()
                d = admit(descriptor, remaining)
                break
            except RemoteCapacityError:
                busy += 1
            finally:
                rpc_time += time.monotonic() - rpc_started
            wait_started = time.monotonic()
            if busy:
                cancelled.wait(min(backoff, max(0, deadline - time.monotonic())))
                backoff_time += time.monotonic() - wait_started
        metrics["t_proxy_d_queue"] = time.monotonic() - started
        started = None
        queue_slots.release()
        queued = False
        installed = response(d, "installed")
        if installed.get("transfer_id") != request.transfer_id:
            raise ValueError("incorrect shared-pool installation acknowledgment")
        metrics.update(installed.get("timings", {}))
        if copy_payloads is not None:
            copy_payloads.update(installed.get("copy_payloads", {}))
        for index in range(1, request.max_tokens):
            item = response(d, "token")
            from .protocol import _token

            _token(item.get("token_id"))
            finished = index + 1 == request.max_tokens or (
                not request.ignore_eos and item["token_id"] == descriptor.eos_token_id
            )
            if (
                item.get("transfer_id") != request.transfer_id
                or item.get("index") != index
                or type(item.get("finished")) is not bool
                or item["finished"] != finished
            ):
                raise ValueError("invalid shared-pool decode token order")
            metrics.update(item.get("timings", {}))
            yield item["token_id"]
            if finished:
                return
    finally:
        if started is not None:
            metrics["t_proxy_d_queue"] = time.monotonic() - started
        if attempts:
            logging.getLogger(__name__).info(
                "pd_admission %s",
                json.dumps(
                    {
                        "request_id": request.transfer_id,
                        "attempts": attempts,
                        "busy": busy,
                        "rpc_s": rpc_time,
                        "backoff_s": backoff_time,
                        "queue_s": metrics.get("t_proxy_d_queue"),
                    }
                ),
            )
        if queued:
            queue_slots.release()
        try:
            if d is not None:
                close_channel(d)  # D retains its own claim until its local CUDA fence.
        finally:
            try:
                if descriptor is not None:
                    directory.call(
                        "handoff_release", handoff_pin_token=descriptor.handoff_pin_token
                    )
            finally:
                if own_directory:
                    directory.close(drained=True)
