"""Self-contained descriptor for a fenced, host-local shared-pool handoff."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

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
        if self.version != 1 or type(self.version) is not int:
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
