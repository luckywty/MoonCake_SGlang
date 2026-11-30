"""CPU attention, real SHM/directory, real service state machines and proxy queue."""

import json
import socket
import threading
import time
from contextlib import contextmanager
from dataclasses import asdict
from uuid import uuid4

import pytest
import torch
from minisgl.disagg.client import PDClient, RemoteCapacityError, response
from minisgl.disagg.control import StartRequest
from minisgl.disagg.dram_protocol import DramConfig
from minisgl.disagg.pool_handoff_client import stream_shared_pool
from minisgl.disagg.pool_handoff_protocol import HandoffDescriptor, SharedPoolHandoffBackend
from minisgl.disagg.routed_client import RoutedPDClient
from minisgl.disagg.service import Session, WorkerService
from minisgl.disagg.shared_dram_directory import SharedDramClient
from minisgl.disagg.shared_dram_pool import READY
from minisgl.disagg.transfer import TransferCapacityError
from pd_cache_reference import cpu_radix_compare  # noqa: F401
from pd_reference import cpu_scheduler, reference_tokens
from test_pd_shared_history import history, until
from test_pd_shm import fake_cuda  # noqa: F401


@contextmanager
def pool_cluster(*, page=16, counts=None, rows=4, radix=False, inference_pools=False):
    schedulers = [
        cpu_scheduler(
            role,
            page_size=page,
            prefill_budget=32,
            max_running_req=rows,
            cache_type="radix" if radix else "naive",
        )
        for role in ("prefill", "decode")
    ]
    with history(schedulers[0].layout, counts or {0: 32, 1: 32}) as cache:
        manifest, path, _, directory, _ = cache
        services = []
        for scheduler in schedulers:
            scheduler.pd_service_config = {
                "dram": asdict(DramConfig(capacity_bytes=manifest.registered_bytes, batch_pages=2)),
                "dram_cache_mode": "shared_shm",
                "shared_dram_manifest": str(path),
                "batch_wait_ms": 0,
                "decode_radix_cache": radix,
                "numa_id": 0,
                "host_id": manifest.host_id,
            }
            with torch.inference_mode(inference_pools):
                services.append(WorkerService(scheduler, SharedPoolHandoffBackend(), 3))
        try:
            yield services[0], services[1], cache
        finally:
            for service in services:
                service.close()
            assert directory.health()["readers"] == 0
            assert directory.health()["temporary_pages"] == 0


class ServiceChannel:
    def __init__(self, service, peers):
        self.service, self.peers = service, peers
        self.session = Session()

    def send(self, message, **kwargs):
        self.service.submit(self.session, json.loads(json.dumps(message)))

    def receive(self, **kwargs):
        deadline = time.monotonic() + kwargs.get("timeout", 3)
        while self.session.outbox.empty():
            for service in self.peers:
                service.step()
            assert time.monotonic() < deadline, [s.snapshot for s in self.peers]
            time.sleep(0.001)
        return self.session.outbox.get_nowait()

    def close(self):
        self.session.cancelled.set()


def run_stream(p, d, prompt, count=4, *, cancel=None, busy=0, timeout=1):
    request = StartRequest(str(uuid4()), 0, tuple(prompt), count, True)
    pc = ServiceChannel(p, (p, d))
    attempts, metrics = [], {}

    def admit(descriptor, remaining):
        attempts.append(descriptor)
        if len(attempts) <= busy:
            raise RemoteCapacityError("injected busy")
        dc = ServiceChannel(d, (p, d))
        dc.send(
            {
                "op": "admit_from_shared_pool",
                "attempt_id": str(uuid4()),
                "descriptor": descriptor.to_object(),
            }
        )
        try:
            response(dc, "admitted")
        except BaseException:
            dc.close()
            raise
        return dc

    stream = stream_shared_pool(
        request,
        pc,
        p._shared_identity(),
        admit,
        timeout=3,
        queue_timeout=timeout,
        backoff=0.001,
        queue_slots=threading.BoundedSemaphore(4),
        cancel=cancel,
        timings=metrics,
    )
    return stream, pc, attempts, metrics


@pytest.mark.parametrize("length", [1, 15, 16, 17, 31, 32, 35, 60])
def test_prompt_full_pages_and_tail_match_reference_and_reclaim(length):
    with pool_cluster() as (p, d, (_, _, _, directory, _)):
        prompt = tuple(i % 30 + 1 for i in range(length))
        stream, pc, attempts, metrics = run_stream(p, d, prompt)
        try:
            first = next(stream)
            assert not d.contexts  # No D reservation before first token.
            assert not attempts
            assert directory.health()["temporary_pages"] == bool(length % 16)
            result = [first, *stream]
            assert result == reference_tokens(prompt, 4)
            assert set(metrics) == {
                "t_p_prefill",
                "t_p_d2h_commit",
                "t_proxy_d_queue",
                "t_d_h2d_install",
                "t_d_step2",
            }
            descriptor = attempts[0]
            assert len(descriptor.pages) == length // 16
            assert descriptor.tail_tokens == length % 16
        finally:
            stream.close()
            pc.close()
        until(lambda: not p.contexts and not d.contexts, step=lambda: (p.step(), d.step()))
        assert directory.health()["readers"] == directory.health()["temporary_pages"] == 0


@pytest.mark.parametrize("length", [32, 33])
def test_shared_prefix_reused_without_d2h_and_d_radix_skips_install(cpu_radix_compare, length):  # noqa: F811
    with pool_cluster(radix=True) as (p, d, (_, _, _, directory, _)):
        prompt = tuple(i % 30 + 1 for i in range(length))
        for repeat in range(2):
            before = directory.stats["allocations"]
            stream, pc, attempts, _ = run_stream(p, d, prompt)
            try:
                assert list(stream) == reference_tokens(prompt, 4)
            finally:
                pc.close()
            until(lambda: not p.contexts and not d.contexts, step=lambda: (p.step(), d.step()))
            if repeat:
                assert directory.stats["allocations"] - before == bool(length % 16)  # Tail only.
                assert d.stats["decode_cache_hit_tokens"] >= 32
        assert directory.health()["handoff_reserved_pages"] == 0


def test_busy_queue_then_success_keeps_same_descriptor(caplog):
    caplog.set_level("INFO", logger="minisgl.disagg.pool_handoff_client")
    with pool_cluster() as (p, d, (_, _, _, directory, _)):
        stream, pc, attempts, metrics = run_stream(p, d, (1, 2, 3, 4, 5), busy=3)
        try:
            assert list(stream) == reference_tokens((1, 2, 3, 4, 5), 4)
            assert len(attempts) == 4
            assert len({a.handoff_pin_token for a in attempts}) == 1
            assert metrics["t_proxy_d_queue"] >= 0.003
        finally:
            stream.close()
            pc.close()
        until(lambda: not p.contexts and not d.contexts, step=lambda: (p.step(), d.step()))
        assert not directory.handoffs
        log = next(r.message for r in caplog.records if r.message.startswith("pd_admission "))
        diagnostic = json.loads(log.split(" ", 1)[1])
        assert diagnostic["attempts"] == 4 and diagnostic["busy"] == 3
        assert diagnostic["backoff_s"] >= 0.003
        assert diagnostic["rpc_s"] >= 0
        assert diagnostic["queue_s"] >= diagnostic["backoff_s"]


@pytest.mark.parametrize("failure", ["timeout", "cancel", "close"])
def test_proxy_timeout_or_cancel_reclaims_every_pin_and_tail(failure):
    with pool_cluster() as (p, d, (_, _, _, directory, _)):
        cancel = threading.Event()
        stream, pc, _, _ = run_stream(
            p, d, tuple(range(17)), cancel=cancel, busy=100000, timeout=0.015
        )
        next(stream)
        if failure == "close":
            stream.close()
        else:
            if failure == "cancel":
                cancel.set()
            with pytest.raises(InterruptedError if failure == "cancel" else TimeoutError):
                next(stream)
        pc.close()
        until(lambda: not p.contexts and not d.contexts, step=lambda: (p.step(), d.step()))
        assert not directory.handoffs
        assert directory.health()["handoff_reserved_pages"] == 0


def test_independent_d_claim_protects_tail_after_proxy_cancellation():
    with pool_cluster() as (p, d, (_, _, _, directory, _)):
        stream, pc, attempts, _ = run_stream(p, d, tuple(range(17)), busy=0)
        try:
            next(stream)
            token, record = next(iter(directory.handoffs.items()))
            assert record.tail is not None
            directory.claim_handoff(
                token,
                "test-d",
                record.transfer_id,
                [e.page.to_object() for e in record.pages],
                record.tail.page.to_object(),
            )
            directory.release_handoff(token, record.owner)
            assert (
                directory.health()["temporary_pages"] == 1
            )  # D's reader survives proxy cancellation.
            directory.read_handoff_done(token, "test-d")
            assert directory.health()["temporary_pages"] == 0
        finally:
            stream.close()
            pc.close()
        until(lambda: not p.contexts and not d.contexts, step=lambda: (p.step(), d.step()))


def test_actual_busy_retries_do_not_poison_request_deduplication(monkeypatch):
    with pool_cluster() as (p, d, (_, _, _, directory, _)):
        reserve = d._reserve_pages
        rejected = []

        def limited(ctx):
            if len(rejected) < 2:
                rejected.append(ctx.request.transfer_id)
                raise TransferCapacityError("decode output budget is busy")
            return reserve(ctx)

        monkeypatch.setattr(d, "_reserve_pages", limited)
        stream, pc, attempts, _ = run_stream(p, d, tuple(range(17)))
        try:
            assert list(stream) == reference_tokens(tuple(range(17)), 4)
            assert len(attempts) == 3 and len(set(rejected)) == 1
        finally:
            stream.close()
            pc.close()
        until(lambda: not p.contexts and not d.contexts, step=lambda: (p.step(), d.step()))
        assert not directory.handoffs


def test_dram_restored_prefix_stays_pinned_and_is_never_written_back():
    with pool_cluster() as (p, d, (_, _, _, directory, _)):
        prompt = tuple(i % 30 for i in range(33))
        for repeat in range(2):
            restored = p.dram_controller.stats["restored_tokens"]
            offloaded = p.dram_controller.stats["offloaded_tokens"]
            stream, pc, _, _ = run_stream(p, d, prompt)
            try:
                next(stream)
                assert directory.health()["readers"] == 3
                list(stream)
            finally:
                pc.close()
            until(lambda: not p.contexts and not d.contexts, step=lambda: (p.step(), d.step()))
            if repeat:
                assert p.dram_controller.stats["restored_tokens"] - restored == 32
                assert p.dram_controller.stats["offloaded_tokens"] - offloaded == 1


def test_barrier1_cancel_keeps_unpublished_grants_until_copy_completes():
    with pool_cluster() as (p, d, (_, _, owner, directory, _)):
        gate = threading.Event()

        class DelayedEvent:
            def query(self):
                return gate.is_set()

        p.dram_controller.events["write"] = [DelayedEvent(), DelayedEvent()]
        channel = ServiceChannel(p, (p, d))
        request = StartRequest(str(uuid4()), 0, tuple(range(17)), 4, True)
        channel.send({"op": "prefill_to_shared_pool", "request": request.to_object()})
        try:
            until(
                lambda: any(
                    c.pool_task is not None and c.pool_task.pending for c in p.contexts.values()
                ),
                step=p.step,
            )
            assert directory.health()["ready_pages"] == 0
            assert channel.session.outbox.empty()
            channel.close()
            for _ in range(5):
                p.step()
            assert p.contexts and directory.handoffs
            gate.set()
            until(lambda: not p.contexts, step=p.step)
            assert not directory.handoffs
        finally:
            gate.set()
            channel.close()


def test_barrier2_cancel_keeps_gpu_pages_and_tail_until_h2d_completes():
    with pool_cluster() as (p, d, (manifest, _, owner, directory, _)):
        gate = threading.Event()

        class DelayedEvent:
            def query(self):
                return gate.is_set()

        d.dram_controller.events["read"] = [DelayedEvent(), DelayedEvent()]
        pc, dc = ServiceChannel(p, (p, d)), ServiceChannel(d, (p, d))
        proxy = SharedDramClient(manifest, domain_id=p.shared_spec.domain_id)
        request = StartRequest(str(uuid4()), 0, tuple(range(17)), 4, True)
        pc.send({"op": "prefill_to_shared_pool", "request": request.to_object()})
        descriptor = HandoffDescriptor.from_object(response(pc, "pool_handoff")["descriptor"])
        token = descriptor.handoff_pin_token
        try:
            proxy.call("handoff_adopt", handoff_pin_token=token)
            pc.send({"op": "handoff_adopted", "transfer_id": request.transfer_id})
            response(pc, "retired")
            dc.send(
                {
                    "op": "admit_from_shared_pool",
                    "attempt_id": str(uuid4()),
                    "descriptor": descriptor.to_object(),
                }
            )
            response(dc, "admitted")
            until(
                lambda: any(
                    c.pool_task is not None and c.pool_task.pending for c in d.contexts.values()
                ),
                step=d.step,
            )
            proxy.call("handoff_release", handoff_pin_token=token)
            dc.close()
            for _ in range(5):
                d.step()
            assert d.contexts and directory.health()["temporary_pages"] == 1
            tail = descriptor.tail
            assert owner.header(tail.numa_id, tail.slot_id) == (tail.generation, READY)
            gate.set()
            until(lambda: not d.contexts, step=d.step)
            assert not directory.handoffs
        finally:
            gate.set()
            pc.close()
            dc.close()
            proxy.close(drained=True)


def test_descriptor_missing_tail_is_rejected_before_d_reservation():
    with pool_cluster() as (p, d, _):
        request = StartRequest(str(uuid4()), 0, tuple(range(17)), 4, True)
        pc = ServiceChannel(p, (p, d))
        pc.send({"op": "prefill_to_shared_pool", "request": request.to_object()})
        raw = response(pc, "pool_handoff")["descriptor"]
        raw["tail"] = None
        try:
            with pytest.raises(ValueError, match="coverage"):
                HandoffDescriptor.from_object(raw)
            assert not d.contexts
        finally:
            pc.close()
        until(lambda: not p.contexts, step=p.step)


def test_single_output_token_retires_without_touching_d():
    with pool_cluster() as (p, d, (_, _, _, directory, _)):
        stream, pc, attempts, metrics = run_stream(p, d, tuple(range(17)), count=1)
        try:
            assert list(stream) == reference_tokens(tuple(range(17)), 1)
            assert not attempts and not d.contexts
            assert "t_d_h2d_install" not in metrics
        finally:
            pc.close()
        until(lambda: not p.contexts, step=p.step)
        assert not directory.handoffs


def test_watermark_waiting_prefill_resumes_when_d_installs_first_request():
    with pool_cluster(counts={0: 4, 1: 4}) as (p, d, (manifest, _, _, directory, _)):
        one, two = ServiceChannel(p, (p, d)), ServiceChannel(p, (p, d))
        dc = ServiceChannel(d, (p, d))
        proxy = SharedDramClient(manifest, domain_id=p.shared_spec.domain_id)
        requests = [
            StartRequest(str(uuid4()), 0, tuple((i + offset) % 30 for i in range(33)), 4, True)
            for offset in (0, 1)
        ]
        for channel, request in zip((one, two), requests, strict=True):
            channel.send({"op": "prefill_to_shared_pool", "request": request.to_object()})
        descriptor = HandoffDescriptor.from_object(response(one, "pool_handoff")["descriptor"])
        try:
            assert directory.health()["handoff_reserved_pages"] == 3
            assert two.session.outbox.empty()
            proxy.call("handoff_adopt", handoff_pin_token=descriptor.handoff_pin_token)
            one.send({"op": "handoff_adopted", "transfer_id": descriptor.request.transfer_id})
            response(one, "retired")
            dc.send(
                {
                    "op": "admit_from_shared_pool",
                    "attempt_id": str(uuid4()),
                    "descriptor": descriptor.to_object(),
                }
            )
            response(dc, "admitted")
            until(lambda: not two.session.outbox.empty(), step=lambda: (p.step(), d.step()))
            assert (
                response(two, "pool_handoff")["descriptor"]["first_token_id"]
                == reference_tokens(requests[1].prompt_ids, 1)[0]
            )
            assert (
                directory.health()["handoff_reserved_pages"]
                <= directory.health()["handoff_pin_limit"]
                == 4
            )
        finally:
            one.close()
            two.close()
            dc.close()
            proxy.close(drained=True)
        until(lambda: not p.contexts and not d.contexts, step=lambda: (p.step(), d.step()))
        assert not directory.handoffs


@contextmanager
def live_services(p, d):
    stop, failures, threads, listeners = threading.Event(), [], [], []

    def run(service, listener):
        try:
            service.run(listener, stop)
        except BaseException as exc:
            failures.append(exc)

    try:
        addresses = []
        for service in (p, d):
            listener = socket.create_server(("127.0.0.1", 0))
            listeners.append(listener)
            addresses.append(f"127.0.0.1:{listener.getsockname()[1]}")
            thread = threading.Thread(target=run, args=(service, listener), daemon=True)
            threads.append(thread)
            thread.start()
        yield addresses
    finally:
        stop.set()
        for thread in threads:
            thread.join(5)
            assert not thread.is_alive()
        for listener in listeners:
            listener.close()
    assert not failures, failures


@pytest.mark.parametrize("routed", [False, True])
def test_real_control_connections_retry_busy_and_generate(routed, monkeypatch):
    with pool_cluster() as (p, d, (_, _, _, directory, _)), live_services(p, d) as addresses:
        reserve, busy_attempts = d._reserve_pages, []

        def reserve_after_busy(ctx):
            if len(busy_attempts) < 2:
                busy_attempts.append(ctx.request.transfer_id)
                raise TransferCapacityError("injected real D admission pressure")
            return reserve(ctx)

        monkeypatch.setattr(d, "_reserve_pages", reserve_after_busy)
        client = None
        try:
            kwargs = {"timeout": 3, "handoff_queue_timeout": 2, "handoff_backoff_ms": 1}
            client = (
                RoutedPDClient([addresses[0]], [addresses[1]], ready_timeout=2, **kwargs)
                if routed
                else PDClient(*addresses, **kwargs)
            )
            metrics = {}
            prompt = tuple(range(17))
            assert client.generate(prompt, 4, ignore_eos=True, timings=metrics) == reference_tokens(
                prompt, 4
            )
            assert len(busy_attempts) == 2
            assert metrics["t_proxy_d_queue"] > 0 and metrics["t_d_step2"] > 0
            until(lambda: not p.contexts and not d.contexts)
            assert directory.health()["temporary_pages"] == 0
        finally:
            if client is not None:
                client.close()


def test_mux_attempt_cancel_waits_for_d_reader_dma_before_tail_reuse():
    with pool_cluster() as (p, d, (_, _, _, directory, _)), live_services(p, d) as addresses:
        gate, cancel = threading.Event(), threading.Event()

        class DelayedEvent:
            def query(self):
                return gate.is_set()

        d.dram_controller.events["read"] = [DelayedEvent(), DelayedEvent()]
        client = RoutedPDClient([addresses[0]], [addresses[1]], timeout=3, ready_timeout=2)
        iterator = client.stream(tuple(range(17)), 4, ignore_eos=True, cancel=cancel)
        errors = []

        def pull():
            try:
                next(iterator)
            except BaseException as exc:
                errors.append(exc)
            finally:
                iterator.close()

        thread = threading.Thread(target=pull)
        try:
            next(iterator)
            thread.start()
            until(
                lambda: any(
                    c.pool_task is not None and c.pool_task.pending for c in d.contexts.values()
                )
            )
            cancel.set()
            thread.join(3)
            assert not thread.is_alive()
            assert len(errors) == 1 and isinstance(errors[0], InterruptedError)
            until(lambda: any(c.session.cancelled.is_set() for c in d.contexts.values()))
            assert directory.health()["temporary_pages"] == 1
            assert directory.health()["readers"] > 0
            gate.set()
            until(lambda: not p.contexts and not d.contexts)
            assert not directory.handoffs
        finally:
            gate.set()
            cancel.set()
            if thread.ident is not None:
                thread.join(3)
            iterator.close()
            client.close()


def test_inference_allocated_copy_buffers_work_during_normal_and_cancel_cleanup():
    with pool_cluster(inference_pools=True) as (p, d, _):
        stream, pc, _, _ = run_stream(p, d, tuple(range(17)))
        try:
            assert list(stream) == reference_tokens(tuple(range(17)), 4)
        finally:
            pc.close()
        until(lambda: not p.contexts and not d.contexts, step=lambda: (p.step(), d.step()))


def test_two_lost_adoption_receipts_replay_before_final_release(monkeypatch):
    with pool_cluster() as (p, d, (manifest, _, _, directory, _)):
        pc = ServiceChannel(p, (p, d))
        request = StartRequest(str(uuid4()), 0, tuple(range(17)), 4, True)
        pc.send({"op": "prefill_to_shared_pool", "request": request.to_object()})
        descriptor = HandoffDescriptor.from_object(response(pc, "pool_handoff")["descriptor"])
        proxy = SharedDramClient(manifest, domain_id=p.shared_spec.domain_id)
        connect = proxy._connect
        failures = []

        def connect_and_lose():
            connect()
            if len(failures) < 2:

                def lose():
                    until(
                        lambda: directory.handoffs[descriptor.handoff_pin_token].owner
                        == proxy.reader_id
                    )
                    failures.append(True)
                    raise TimeoutError("injected lost adoption receipt")

                monkeypatch.setattr(proxy.channel, "receive", lose)

        monkeypatch.setattr(proxy, "_connect", connect_and_lose)
        try:
            with pytest.raises(TimeoutError):
                proxy.call("handoff_adopt", handoff_pin_token=descriptor.handoff_pin_token)
            proxy.call("handoff_release", handoff_pin_token=descriptor.handoff_pin_token)
            assert len(failures) == 2 and not directory.handoffs
            assert directory.health()["readers"] == 0
        finally:
            proxy.close(drained=True)
            pc.close()
        until(lambda: not p.contexts, step=p.step)


def test_publishes_and_retires_handoff_while_next_prefill_is_still_running():
    """A held compute fence must not starve an earlier copy/commit/adoption."""
    with pool_cluster() as (p, d, (manifest, _, _, directory, _)):
        copied, compute_done = threading.Event(), threading.Event()
        p.dram_controller.events["write"] = [
            type("CopyEvent", (), {"query": lambda _: copied.is_set()})() for _ in range(2)
        ]
        channel = ServiceChannel(p, (p, d))
        request = StartRequest(str(uuid4()), 0, tuple(range(17)), 4, True)
        channel.send({"op": "prefill_to_shared_pool", "request": request.to_object()})
        until(lambda: any(c.phase == "pool_writing" for c in p.contexts.values()), step=p.step)
        p.step()
        ctx = p.contexts[channel.session]
        ctx.pool_task.future.result(timeout=3)
        assert channel.session.outbox.empty()
        failures = []

        class LongPrefill:
            def query(self):
                return compute_done.is_set()

            def synchronize(self):
                raise AssertionError("shared-pool compute must use cooperative event queries")

        def wait_for_compute():
            try:
                with torch.inference_mode(), p.s.execution():
                    p._wait_compute(LongPrefill())
            except BaseException as exc:
                failures.append(exc)

        thread = threading.Thread(target=wait_for_compute)
        proxy = SharedDramClient(manifest, domain_id=p.shared_spec.domain_id)
        thread.start()
        try:
            copied.set()
            message = channel.session.outbox.get(timeout=2)
            assert message["status"] == "pool_handoff" and not compute_done.is_set()
            descriptor = HandoffDescriptor.from_object(message["descriptor"])
            proxy.call("handoff_adopt", handoff_pin_token=descriptor.handoff_pin_token)
            channel.send({"op": "handoff_adopted", "transfer_id": request.transfer_id})
            assert channel.session.outbox.get(timeout=2)["status"] == "retired"
            assert not compute_done.is_set() and not p.contexts
            proxy.call("handoff_release", handoff_pin_token=descriptor.handoff_pin_token)
            assert not directory.handoffs
        finally:
            copied.set()
            compute_done.set()
            thread.join(3)
            assert not thread.is_alive()
            channel.close()
            proxy.close(drained=True)
        assert not failures, failures


def test_compute_poll_records_cancel_without_freeing_current_gpu_batch():
    with pool_cluster() as (p, d, _):
        stream, pc, _, _ = run_stream(p, d, tuple(range(17)), count=12)
        compute_done = threading.Event()
        failures = []
        thread = None
        try:
            next(stream)
            next(stream)  # D is installed and still owns a live Decode row.
            ctx = next(c for c in d.contexts.values() if c.phase == "decode")
            free_rows = d.s.table_manager.available_size

            class HeldDecode:
                def query(self):
                    return compute_done.is_set()

            def wait_for_compute():
                try:
                    with torch.inference_mode(), d.s.execution():
                        d._wait_compute(HeldDecode())
                except BaseException as exc:
                    failures.append(exc)

            thread = threading.Thread(target=wait_for_compute)
            thread.start()
            d.submit(ctx.session, {"op": "cancel", "transfer_id": ctx.request.transfer_id})
            assert ctx.session.cancelled.wait(2)
            assert ctx.session in d.contexts and ctx.req is not None
            assert d.s.table_manager.available_size == free_rows
            compute_done.set()
            thread.join(3)
            assert not thread.is_alive() and not failures
        finally:
            compute_done.set()
            if thread is not None:
                thread.join(3)
            stream.close()
            pc.close()
        until(lambda: not p.contexts and not d.contexts, step=lambda: (p.step(), d.step()))


def test_control_channel_disables_nagle_without_touching_unix_sockets():
    from minisgl.disagg.control import Channel

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as tcp:
        Channel(tcp, 1)
        assert tcp.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) == 1
    left, right = socket.socketpair()
    with left, right:
        Channel(left, 1).send({"op": "unix-still-works"})
        assert Channel(right, 1).receive() == {"op": "unix-still-works"}
