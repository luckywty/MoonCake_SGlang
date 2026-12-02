"""Self-contained descriptor for a fenced, host-local shared-pool handoff."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field

from .control import StartRequest
from .protocol import KVLayout, _token
from .shared_dram_pool import SharedPage

MODE = "shared_pool_handoff"
TIMINGS = ("t_p_prefill", "t_p_d2h_commit", "t_proxy_d_queue", "t_d_h2d_install", "t_d_step2")


@dataclass(frozen=True)
class HandoffDescriptor:
    request: StartRequest
    layout: KVLayout
    first_token_id: int
    eos_token_id: int | None
    pages: tuple[SharedPage, ...]
    tail: SharedPage | None
    tail_tokens: int
    handoff_pin_token: str
    host_id: str
    pool: str
    domain_id: str
    timings: dict
    version: int = 1

    def __post_init__(self):
        self._validate_common(1)

    def _validate_common(self, version):
        if self.version != version or type(self.version) is not int:
            raise ValueError("unsupported shared-pool descriptor version")
        _token(self.first_token_id)
        if self.eos_token_id is not None:
            _token(self.eos_token_id)
        whole, tail = divmod(len(self.request.prompt_ids), self.layout.page_size)
        if (
            len(self.pages) != whole
            or self.tail_tokens != tail
            or bool(self.tail) != bool(tail)
            or not re.fullmatch(r"[a-f0-9]{32}", self.handoff_pin_token)
            or not re.fullmatch(r"[a-f0-9]{64}", self.domain_id)
            or not self.host_id
            or not self.pool
        ):
            raise ValueError("invalid shared-pool descriptor coverage/identity")
        pages = (*self.pages, *((self.tail,) if self.tail else ()))
        if len({(p.numa_id, p.slot_id) for p in pages}) != len(pages):
            raise ValueError("repeated shared-pool slot")
        for page in pages:
            SharedPage.from_object(page.to_object())
            if page.lease_id:
                raise ValueError("ordinary page leases cannot be used as handoff descriptors")
        if any(
            k not in TIMINGS or type(v) not in (int, float) or not math.isfinite(v) or v < 0
            for k, v in self.timings.items()
        ):
            raise ValueError("invalid shared-pool timings")

    @property
    def remaining_tokens(self):
        if not self.request.ignore_eos and self.first_token_id == self.eos_token_id:
            return 0
        return self.request.max_tokens - 1

    def to_object(self):
        data = asdict(self)
        data["request"] = self.request.to_object()
        return data

    @classmethod
    def from_object(cls, data):
        if not isinstance(data, dict) or set(data) != set(cls.__dataclass_fields__):
            raise ValueError("invalid shared-pool descriptor fields")
        data = dict(data)
        data["request"] = StartRequest.from_object(data["request"])
        data["layout"] = KVLayout(**data["layout"])
        data["pages"] = tuple(SharedPage.from_object(p) for p in data["pages"])
        data["tail"] = SharedPage.from_object(data["tail"]) if data["tail"] is not None else None
        return cls(**data)


@dataclass(frozen=True)
class HandoffDescriptorV2(HandoffDescriptor):
    """Request-scoped KV provenance bound to the directory's immutable grant.

    Diagnostics use their own bounded schema; original five timing names retain
    exactly their v1 meanings. REQUEST_ONLY always uses algorithm version 1.
    """

    version: int = 2
    cache_policy: str = "REQUEST_ONLY"
    page_kinds: tuple[str, ...] = ()
    recompute_policy_version: int = 1
    diagnostics: dict = field(default_factory=lambda: {"version": 1})

    def __post_init__(self):
        if (not isinstance(self.request, StartRequest) or not isinstance(self.layout, KVLayout)
                or not isinstance(self.pages, tuple) or not isinstance(self.timings, dict)
                or any(not isinstance(page, SharedPage) for page in self.pages)
                or (self.tail is not None and not isinstance(self.tail, SharedPage))):
            raise ValueError("invalid v2 descriptor component types")
        self._validate_common(2)
        if self.cache_policy not in ("EXACT", "REQUEST_ONLY"):
            raise ValueError("unsupported handoff cache policy")
        if (not isinstance(self.page_kinds, tuple) or len(self.page_kinds) != len(self.pages)
                or any(kind not in ("EXACT_HISTORY", "REQUEST_TEMP") for kind in self.page_kinds)):
            raise ValueError("invalid handoff page kinds")
        first_temp = next((i for i, kind in enumerate(self.page_kinds)
                           if kind == "REQUEST_TEMP"), len(self.page_kinds))
        if any(kind != "REQUEST_TEMP" for kind in self.page_kinds[first_temp:]):
            raise ValueError("accurate history must remain a contiguous prefix")
        expected = 1 if self.cache_policy == "REQUEST_ONLY" else 0
        if type(self.recompute_policy_version) is not int or self.recompute_policy_version != expected:
            raise ValueError("unsupported recompute policy version")
        if self.cache_policy == "EXACT" and first_temp != len(self.pages):
            raise ValueError("EXACT handoff cannot carry request-only whole pages")
        if self.cache_policy == "REQUEST_ONLY" and first_temp == len(self.pages) and self.tail is None:
            raise ValueError("REQUEST_ONLY handoff needs request-only output storage")
        _validate_diagnostics(self.diagnostics)
        object.__setattr__(self, "diagnostics", {
            key: dict(value) if isinstance(value, dict) else value
            for key, value in self.diagnostics.items()
        })

    @classmethod
    def from_object(cls, data):
        if not isinstance(data, dict) or set(data) != set(cls.__dataclass_fields__):
            raise ValueError("invalid v2 shared-pool descriptor fields")
        data = dict(data)
        if not isinstance(data["page_kinds"], (list, tuple)):
            raise ValueError("invalid v2 handoff page kinds")
        data["page_kinds"] = tuple(data["page_kinds"])
        data["request"] = StartRequest.from_object(data["request"])
        data["layout"] = KVLayout(**data["layout"])
        data["pages"] = tuple(SharedPage.from_object(p) for p in data["pages"])
        data["tail"] = SharedPage.from_object(data["tail"]) if data["tail"] is not None else None
        return cls(**data)


def _validate_diagnostics(data):
    if (not isinstance(data, dict) or "version" not in data
            or set(data) - {"version", "metrics", "timings", "fallback_reason"}
            or type(data["version"]) is not int or data["version"] != 1):
        raise ValueError("unsupported recompute diagnostics schema")
    for name in ("metrics", "timings"):
        values = data.get(name, {})
        if not isinstance(values, dict) or len(values) > 32:
            raise ValueError("recompute diagnostics exceed metadata bound")
        if any(not isinstance(key, str) or not 1 <= len(key.encode()) <= 64
               or type(value) not in (int, float) or value < 0
               or (type(value) is int and value > 2**63 - 1)
               or (type(value) is float and not math.isfinite(value))
               for key, value in values.items()):
            raise ValueError("invalid recompute diagnostics value")
    reason = data.get("fallback_reason")
    if reason is not None and (not isinstance(reason, str) or len(reason.encode()) > 256):
        raise ValueError("invalid recompute fallback reason")


def parse_handoff_descriptor(data):
    """Select a strict parser before allocation; unknown versions never downgrade."""
    if not isinstance(data, dict) or type(data.get("version")) is not int:
        raise ValueError("invalid shared-pool descriptor version")
    cls = {1: HandoffDescriptor, 2: HandoffDescriptorV2}.get(data["version"])
    if cls is None:
        raise ValueError("unsupported shared-pool descriptor version")
    return cls.from_object(data)


@dataclass(frozen=True)
class HandoffCapabilities:
    """Explicit opt-in advertised independently by P, proxy, D and directory."""

    descriptor_versions: tuple[int, ...] = (1,)
    fragment_rpc_versions: tuple[int, ...] = ()
    page_kinds: tuple[str, ...] = ("EXACT_HISTORY",)
    cache_policies: tuple[str, ...] = ("EXACT",)
    recompute_policy_versions: tuple[int, ...] = ()
    diagnostics_versions: tuple[int, ...] = ()
    enabled: bool = False
    version: int = 1

    def __post_init__(self):
        if type(self.version) is not int or self.version != 1 or type(self.enabled) is not bool:
            raise ValueError("unsupported handoff capabilities schema")
        for name in ("descriptor_versions", "fragment_rpc_versions",
                     "recompute_policy_versions", "diagnostics_versions"):
            values = getattr(self, name)
            if (not isinstance(values, tuple) or len(values) > 8
                    or any(type(value) is not int or not 1 <= value <= 255 for value in values)
                    or len(values) != len(set(values))):
                raise ValueError("invalid handoff capabilities versions")
        for name, allowed in (("page_kinds", {"EXACT_HISTORY", "REQUEST_TEMP"}),
                              ("cache_policies", {"EXACT", "REQUEST_ONLY"})):
            values = getattr(self, name)
            if (not isinstance(values, tuple)
                    or any(not isinstance(value, str) or value not in allowed for value in values)
                    or len(values) != len(set(values))):
                raise ValueError("invalid handoff capabilities policies")

    @classmethod
    def for_recompute(cls, enabled=False):
        if type(enabled) is not bool:
            raise ValueError("recompute capability enable must be boolean")
        return cls((1, 2), (1,), ("EXACT_HISTORY", "REQUEST_TEMP"),
                   ("EXACT", "REQUEST_ONLY"), (1,), (1,), True) if enabled else cls()

    def to_object(self):
        return {key: list(value) if isinstance(value, tuple) else value
                for key, value in asdict(self).items()}

    @classmethod
    def from_object(cls, data):
        if not isinstance(data, dict) or set(data) != set(cls.__dataclass_fields__):
            raise ValueError("invalid handoff capabilities fields")
        data = dict(data)
        for key in ("descriptor_versions", "fragment_rpc_versions", "page_kinds",
                    "cache_policies", "recompute_policy_versions", "diagnostics_versions"):
            if not isinstance(data[key], list):
                raise ValueError("invalid handoff capabilities array")
            data[key] = tuple(data[key])
        return cls(**data)


def require_recompute_capabilities(*peers):
    """Fail before resources are acquired unless every peer supports the contract."""
    if not peers:
        raise ValueError("missing selective recompute capabilities")
    for peer in peers:
        if isinstance(peer, dict):
            peer = HandoffCapabilities.from_object(peer)
        if not isinstance(peer, HandoffCapabilities) or not (
            peer.enabled and 2 in peer.descriptor_versions and 1 in peer.fragment_rpc_versions
            and {"EXACT_HISTORY", "REQUEST_TEMP"} <= set(peer.page_kinds)
            and {"EXACT", "REQUEST_ONLY"} <= set(peer.cache_policies)
            and 1 in peer.recompute_policy_versions and 1 in peer.diagnostics_versions
        ):
            raise ValueError("selective recompute requires compatible v2 handoff capabilities")
    return True


class SharedPoolHandoffBackend:
    """No relay, receive ticket, data socket, or layer-ready hook in this mode."""

    name = transfer_mode = MODE
    layered_transfer = False
    endpoint = MODE

    def __init__(self, max_transfer_bytes=1024**3):
        self.max_transfer_bytes = max_transfer_bytes

    def bind_device(self, device):
        pass

    def configure_pipeline(self, scheduler):
        pass

    def health(self):
        return {"status": "ready"}

    def close(self):
        pass
