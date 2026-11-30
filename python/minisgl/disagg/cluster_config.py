"""Pure configuration validation for local P/D clusters and remote pools."""

import logging
from dataclasses import dataclass

from .control import endpoint_address, endpoint_name

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class HostStagingPlan:
    max_tokens: int
    payload_bytes: int
    group_bytes: int
    registered_bytes: int
    gpu_bytes: int


def host_staging_plan(
    *,
    max_seq_len,
    bytes_per_token,
    layers,
    layers_per_chunk,
    staging_slots,
    max_transfer_bytes,
    max_registered_bytes,
    rows,
    prefill,
):
    """One main-TE registration budget; GPU workspaces are reserved separately."""
    for value in (
        max_seq_len,
        bytes_per_token,
        layers,
        layers_per_chunk,
        staging_slots,
        max_transfer_bytes,
        max_registered_bytes,
        rows,
    ):
        if type(value) is not int or value < 1:
            raise ValueError("host_dram staging dimensions and budgets must be positive integers")
    tokens = min(max_seq_len, max_transfer_bytes // bytes_per_token)
    if not tokens or bytes_per_token % layers:
        raise ValueError("host_dram transfer limit cannot hold one valid KV token")

    def align(size):
        return (size + 255) // 256 * 256

    payload = tokens * bytes_per_token
    group = align(tokens * (bytes_per_token // layers) * min(layers, layers_per_chunk))
    registered = (
        staging_slots * group
        if prefill
        else min(max_registered_bytes // 256 * 256, rows * align(payload))
    )
    required = staging_slots * group if prefill else align(payload)
    if required > max_registered_bytes:
        raise ValueError(
            f"host_dram {'sender ring' if prefill else 'receive pool'} requires {required} "
            f"registered bytes, exceeding --pd-max-registered-bytes={max_registered_bytes}; "
            "increase the budget, lower --pd-max-transfer-bytes or reduce --pd-layers-per-chunk"
        )
    return HostStagingPlan(tokens, payload, group, registered, group + tokens * 8)


def shm_staging_plan(config, *, manifest=None):
    """Use the main host staging geometry; pinning budgets include BOTH segments.

    Every Worker registers the whole host pool, so the final check covers all P
    partitions, headers and OS-page padding, rather than just one P's ring.
    """
    maximum = config.pd_max_transfer_bytes
    budget = (
        2 * maximum if config.pd_max_registered_bytes is None else config.pd_max_registered_bytes
    )
    model = config.model_config
    per_token = 2 * model.num_layers * model.num_kv_heads * model.head_dim * config.dtype.itemsize
    plan = host_staging_plan(
        max_seq_len=config.max_seq_len,
        bytes_per_token=per_token,
        layers=model.num_layers,
        layers_per_chunk=config.pd_layers_per_chunk,
        staging_slots=config.pd_staging_slots
        + (
            0
            if manifest is not None and len(manifest.node_slots) == 1
            else config.pd_shm_overflow_slots
        ),
        max_transfer_bytes=maximum,
        max_registered_bytes=budget,
        rows=config.max_running_req,
        prefill=True,
    )
    if manifest is not None:
        from .numa import host_id

        manifest.validate(budget=budget, local_host=host_id())
        if (
            manifest.group_bytes,
            manifest.max_tokens,
            manifest.bytes_per_token,
            manifest.layers,
            manifest.layers_per_chunk,
        ) != (
            plan.group_bytes,
            plan.max_tokens,
            per_token,
            model.num_layers,
            config.pd_layers_per_chunk,
        ):
            raise ValueError("Worker model/transfer geometry differs from shared relay manifest")
        if config.pd_host_id != manifest.host_id or config.pd_numa_id not in manifest.node_slots:
            raise ValueError("Worker host/NUMA identity differs from shared relay manifest")
        if config.worker_role.value == "prefill":
            try:
                partition = manifest.partition(config.worker_id)
            except StopIteration as exc:
                raise ValueError("P Worker has no exclusive shared relay partition") from exc
            if (
                partition.numa_id != config.pd_numa_id
                or len(partition.local_slots) != config.pd_staging_slots
                or len(partition.overflow_slots)
                != (config.pd_shm_overflow_slots if len(manifest.node_slots) == 2 else 0)
            ):
                raise ValueError("P Worker shared relay partition/slot configuration differs")
    return plan


def main_registered_budget(config):
    budget = getattr(config, "pd_max_registered_bytes", None)
    budget = 2 * config.pd_max_transfer_bytes if budget is None else budget
    if getattr(config, "pd_dram_cache_mode", "private") == "shared_shm":
        from pathlib import Path

        from .shared_dram_pool import SharedDramManifest

        if not getattr(config, "pd_shared_dram_manifest", None):
            raise ValueError("shared_shm requires --pd-shared-dram-manifest from the launcher")
        manifest = SharedDramManifest.from_json(Path(config.pd_shared_dram_manifest).read_text())
        budget -= manifest.registered_bytes
    return budget


def validate_shared_history(config, *, manifest=None, check_worker=True, check_segments=True):
    from pathlib import Path

    from .numa import host_id
    from .shared_dram_pool import SharedDramManifest

    if (
        getattr(config, "pd_transfer_backend", "tcp") == "shared_pool_handoff"
        and getattr(config, "pd_dram_cache_mode", "private") != "shared_shm"
    ):
        raise ValueError("shared_pool_handoff requires shared_shm")
    if getattr(config, "pd_dram_cache_mode", "private") != "shared_shm":
        return None
    if not config.pd_dram.enabled or config.pd_dram.remote_enabled:
        raise ValueError(
            "shared_shm needs cache capacity and is separate from private Host TE pulling"
        )
    if manifest is None:
        if not config.pd_shared_dram_manifest:
            raise ValueError("shared_shm requires a launcher-owned shared history manifest")
        manifest = SharedDramManifest.from_json(Path(config.pd_shared_dram_manifest).read_text())
    budget = config.pd_max_registered_bytes
    budget = 2 * config.pd_max_transfer_bytes if budget is None else budget
    manifest.validate(budget=min(budget, config.pd_dram.capacity_bytes), local_host=host_id())
    model = config.model_config
    page_bytes = (
        2
        * model.num_layers
        * model.num_kv_heads
        * model.head_dim
        * config.dtype.itemsize
        * config.page_size
    )
    if (
        manifest.page_bytes != page_bytes
        or manifest.page_size != config.page_size
        or manifest.cache_namespace != config.pd_cache_namespace
    ):
        raise ValueError("shared history model geometry/page size/namespace differs")
    if check_worker and (
        manifest.worker_numa.get(config.worker_id) != config.pd_numa_id
        or config.pd_host_id != manifest.host_id
    ):
        raise ValueError("shared history Worker identity differs from launcher manifest")
    if check_segments:
        for node in manifest.node_slots:
            path = Path("/dev/shm") / manifest.segment_name(node)[1:]
            if not path.is_file() or path.stat().st_size != manifest.segment_bytes(node):
                raise ValueError("shared history segment is missing or has an incorrect size")
        if not Path(manifest.directory_socket).exists():
            raise ValueError("shared history directory is unavailable")
    remaining = budget - manifest.registered_bytes
    if config.pd_transfer_backend == "mooncake" and remaining < config.pd_max_transfer_bytes:
        raise ValueError("combined shared history and main TE registration budget is too small")
    if (
        config.pd_transfer_backend == "mooncake"
        and config.pd_mooncake_transport_mode == "host_dram"
    ):
        # The launcher validates both roles before it creates pools/children.
        # Main TE buffers may only consume the budget left after history SHM.
        for prefill in (True, False):
            host_staging_plan(
                max_seq_len=config.max_seq_len,
                bytes_per_token=page_bytes // config.page_size,
                layers=model.num_layers,
                layers_per_chunk=config.pd_layers_per_chunk,
                staging_slots=config.pd_staging_slots,
                max_transfer_bytes=config.pd_max_transfer_bytes,
                max_registered_bytes=remaining,
                rows=config.max_running_req,
                prefill=prefill,
            )
    if config.pd_transfer_backend == "shm_dram":
        from .shm_relay_pool import RelayManifest

        if not getattr(config, "pd_shm_manifest", None):
            raise ValueError("shm_dram requires --pd-shm-manifest from the launcher")
        relay = RelayManifest.from_json(Path(config.pd_shm_manifest).read_text())
        if manifest.name == relay.name:
            raise ValueError("shared history and P/D relay must use distinct segments")
        relay.validate(budget=remaining, local_host=manifest.host_id)
    return manifest


def values(items):
    if items is None:
        return []
    if isinstance(items, str):
        items = [items]
    result = [part.strip() for item in items for part in item.split(",")]
    if any(not part for part in result):
        raise ValueError("empty list entry")
    return result


def validate_mooncake_port(port):
    # Match classic TE's ValidatePortRange; otherwise it silently falls back to
    # its default range, which would defeat per-process fixed-port isolation.
    if type(port) is not int or not 1024 <= port <= 65535 or 32768 <= port <= 60999:
        raise ValueError(
            "Mooncake RPC port must be 1024..32767 or 61000..65535; "
            "32768..60999 is the excluded ephemeral port range"
        )


def worker_port_bindings(
    worker_id, control, data=None, gpu_te=None, host_te=None, *, native_gpu=True
):
    if type(control) is not int:
        raise ValueError(f"{worker_id} control port must be an integer")
    result = [
        (f"{worker_id} control", control, False),
        (f"{worker_id} distributed", control + 1, False),
    ]
    for label, port, native in (
        ("data", data, False),
        ("main TE", gpu_te, native_gpu),
        ("Host TE", host_te, True),
    ):
        if port is not None:
            result.append((f"{worker_id} {label}", port, native))
    return result


def validate_port_bindings(bindings):
    """Validate the whole known plan before any child/listener/native engine starts."""
    occupied, ephemeral = {}, []
    for label, port, native in bindings:
        if type(port) is not int or not 0 < port < 65536:
            raise ValueError(f"invalid {label} port {port!r}; expected 1..65535")
        if port in occupied:
            raise ValueError(f"port {port} overlaps: {occupied[port]} and {label} must be distinct")
        occupied[port] = label
        if native:
            try:
                validate_mooncake_port(port)
            except ValueError as exc:
                raise ValueError(f"{label}: {exc}") from exc
        elif 32768 <= port <= 60999:
            ephemeral.append(f"{label}={port}")
    if ephemeral:
        logger.warning(
            "Ports in ephemeral range 32768..60999 may collide with outgoing connections: %s; "
            "prefer ports outside that range (fixed TE ports reject it)",
            ", ".join(ephemeral),
        )


def validate_cluster_ports(specs, *, gateway_port=None, backend="tcp"):
    bindings = [] if gateway_port is None else [("gateway HTTP", gateway_port, False)]
    for spec in specs:
        bindings.extend(
            worker_port_bindings(
                spec.worker_id,
                spec.control_port,
                spec.data_port,
                spec.mooncake_port,
                spec.dram_port,
                native_gpu=backend == "mooncake",
            )
        )
    validate_port_bindings(bindings)


def add_routing_args(parser):
    from .routing_policy import add_policy_args

    add_policy_args(parser)
    parser.add_argument("--num-prefill-workers", type=int, default=None)
    parser.add_argument("--num-decode-workers", type=int, default=None)
    parser.add_argument("--prefill-addrs", nargs="+", default=None)
    parser.add_argument("--decode-addrs", nargs="+", default=None)
    parser.add_argument("--routing-seed", type=int, default=None)
    parser.add_argument("--health-interval", type=float, default=2.0)
    parser.add_argument("--health-timeout", type=float, default=3.0)
    parser.add_argument("--worker-ready-timeout", type=float, default=300.0)
    parser.add_argument("--max-quarantined-bytes", type=int, default=0)


def remote_addresses(args):
    p, d = values(args.prefill_addrs), values(args.decode_addrs)
    if bool(p) != bool(d):
        raise ValueError("--prefill-addrs and --decode-addrs must be supplied together")
    for count in (args.num_prefill_workers, args.num_decode_workers):
        if count is not None and count < 1:
            raise ValueError("N and M must both be at least 1")
    if p:
        for count, endpoints in ((args.num_prefill_workers, p), (args.num_decode_workers, d)):
            if count is not None and count != len(endpoints):
                raise ValueError("Worker count differs from its address list length")
        parsed = [endpoint_address(address) for address in p + d]
        if len(set(parsed)) != len(parsed):
            raise ValueError("Worker endpoints must be unique across roles")
    return p, d


@dataclass(frozen=True)
class WorkerSpec:
    worker_id: str
    role: str
    gpu: str
    host: str
    control_port: int
    mooncake_port: int
    data_port: int
    numa_node: int | None = None
    rdma_device: str = ""
    dram_port: int | None = None
    numa_id: int = 0
    host_id: str = ""
    cpu_numa_node: int | None = None

    @property
    def endpoint(self):
        return endpoint_name(self.host, self.control_port)


def local_plan(args, visible_gpus, *, topology=None):
    n = 1 if args.num_prefill_workers is None else args.num_prefill_workers
    m = 1 if args.num_decode_workers is None else args.num_decode_workers
    if any(type(count) is not int or count < 1 for count in (n, m)):
        raise ValueError("N and M must both be at least 1")
    if n + m > len(visible_gpus):
        raise ValueError(
            f"TP=1 needs {n + m} distinct GPUs, but only {len(visible_gpus)} are visible"
        )
    pg, dg = values(args.prefill_gpus), values(args.decode_gpus)
    if pg and len(pg) != n or dg and len(dg) != m:
        raise ValueError("GPU mapping length must match its Worker count")
    explicit = pg + dg
    if len(set(explicit)) != len(explicit) or any(gpu not in visible_gpus for gpu in explicit):
        raise ValueError("GPU mappings must be distinct members of CUDA_VISIBLE_DEVICES")
    from .numa import gpu_numa_nodes, host_id, mixed_gpu_layout

    override = getattr(args, "gpu_numa_map", None)
    if topology is None:
        import os

        override = override or os.environ.get("MINISGL_GPU_NUMA_MAP")
        topology = (
            gpu_numa_nodes(visible_gpus, override=override)
            if override is not None
            else dict.fromkeys(visible_gpus, 0)
        )
    if not explicit:
        pg, dg = mixed_gpu_layout(visible_gpus, topology, n, m)
    remaining = [gpu for gpu in visible_gpus if gpu not in pg + dg]
    if not pg:
        pg, remaining = remaining[:n], remaining[n:]
    if not dg:
        dg = remaining[:m]
    host = args.worker_advertise_host or args.worker_host
    if host in ("0.0.0.0", "::"):
        raise ValueError("wildcard Worker bind requires --worker-advertise-host")
    endpoint_address(endpoint_name(host, args.base_control_port))
    specs = []
    for role, count, gpus, numa, hcas in (
        ("prefill", n, pg, values(args.prefill_numa_nodes), values(args.prefill_rdma_devices)),
        ("decode", m, dg, values(args.decode_numa_nodes), values(args.decode_rdma_devices)),
    ):
        cpu_numa = values(getattr(args, f"{role}_cpu_numa_nodes", None))
        if (
            numa
            and len(numa) != count
            or hcas
            and len(hcas) != count
            or cpu_numa
            and len(cpu_numa) != count
        ):
            raise ValueError("NUMA/HCA mappings must have one entry per Worker")
        for i, gpu in enumerate(gpus):
            index = len(specs)
            control = args.base_control_port + 2 * index
            te = args.base_mooncake_port + 2 * index
            dram_port = None
            if getattr(args, "dram_remote_enabled", False):
                dram_port = getattr(args, "base_dram_port", 25000) + index
            node = int(numa[i]) if numa else None
            cpu_node = int(cpu_numa[i]) if cpu_numa else None
            if (node is not None and node < 0) or (cpu_node is not None and cpu_node < 0):
                raise ValueError("NUMA nodes must be nonnegative")
            hca = hcas[i].replace("+", ",") if hcas else ""
            if any(not token or "/" in token for token in hca.split(",")) and hca:
                raise ValueError("invalid HCA mapping")
            specs.append(
                WorkerSpec(
                    f"{role[0]}-{i}",
                    role,
                    gpu,
                    host,
                    control,
                    te,
                    te + 1,
                    node,
                    hca,
                    dram_port,
                    node if node is not None else topology[gpu],
                    host_id(),
                    cpu_node,
                )
            )
    validate_cluster_ports(
        specs, gateway_port=None if args.no_gateway else args.port, backend=args.pd_transfer_backend
    )
    return specs
