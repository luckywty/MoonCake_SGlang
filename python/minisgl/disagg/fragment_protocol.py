"""Bounded P2 directory RPCs; independent of the unchanged v1 P/D descriptor.

These host-local operations do not negotiate a serving capability. Callers must
explicitly construct a fragment-enabled directory; no serving path calls them.
"""

from __future__ import annotations

from .fragment_index import FragmentMatch
from .shared_dram_pool import SharedPage

FRAGMENT_RPC_VERSION = 1
MAX_FRAGMENT_TOKENS = 8192
MAX_FRAGMENT_MATCHES = 128
_FIELDS = {
    "fragment_register": {"source_id", "tokens", "pages", "domain_id", "cache_policy"},
    "fragment_lookup": {"tokens", "domain_id", "exact_prefix_length", "preferred_numa_id"},
    "recompute_begin": {"transfer_id", "tokens", "matches", "exact_prefix_pages",
                        "preferred_numa_id"},
    "fragment_reads_done": {"grant_id", "drained"},
}
FRAGMENT_OPS = frozenset(_FIELDS)


def _tokens(value):
    if (not isinstance(value, list) or not 1 <= len(value) <= MAX_FRAGMENT_TOKENS
            or any(type(token) is not int or not 0 <= token < 2**31 for token in value)):
        raise ValueError("fragment tokens must be a bounded nonempty int32 list")
    return tuple(value)


def _pages(value):
    if not isinstance(value, list) or len(value) > MAX_FRAGMENT_TOKENS // 16:
        raise ValueError("fragment pages exceed the metadata bound")
    return tuple(SharedPage.from_object(page) for page in value)


def fragment_rpc(directory, owner, message):
    """Validate a complete directory extension before invoking a mutation.

    Owner identity comes from the authenticated connection, never the payload.
    The existing server's sequence cache provides response-loss replay.
    """
    op = message.get("op")
    if op not in _FIELDS or set(message) != _FIELDS[op] | {"op", "seq", "fragment_version"}:
        raise ValueError("invalid fragment RPC fields")
    if (type(message["fragment_version"]) is not int
            or message["fragment_version"] != FRAGMENT_RPC_VERSION):
        raise ValueError("unsupported fragment directory RPC version")
    if op == "fragment_register":
        records = directory.register_fragments(
            message["source_id"], _tokens(message["tokens"]), _pages(message["pages"]),
            message["domain_id"], owner, cache_policy=message["cache_policy"],
        )
        return [record.to_object() for record in records]
    if op == "fragment_lookup":
        prefix, node = message["exact_prefix_length"], message["preferred_numa_id"]
        if (type(prefix) is not int or prefix < 0 or prefix % 16
                or type(node) is not int or node < 0):
            raise ValueError("invalid fragment prefix/NUMA position")
        matches = directory.lookup_fragments(
            _tokens(message["tokens"]), message["domain_id"],
            exact_prefix_length=prefix, preferred_numa_id=node,
        )
        return [match.to_object() for match in matches]
    if op == "recompute_begin":
        matches = message["matches"]
        if not isinstance(matches, list) or len(matches) > MAX_FRAGMENT_MATCHES:
            raise ValueError("fragment match count exceeds the metadata bound")
        node = message["preferred_numa_id"]
        if type(node) is not int or node < 0:
            raise ValueError("invalid fragment NUMA identity")
        return directory.begin_recompute_handoff(
            message["transfer_id"], _tokens(message["tokens"]),
            tuple(FragmentMatch.from_object(match) for match in matches),
            _pages(message["exact_prefix_pages"]), node, owner,
        )
    if type(message["drained"]) is not bool:
        raise ValueError("fragment release needs an explicit boolean DMA fence")
    return directory.finish_fragment_reads(message["grant_id"], owner, drained=message["drained"])
