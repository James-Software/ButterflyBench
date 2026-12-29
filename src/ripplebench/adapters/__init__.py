"""Adapter registry.

Adapters are imported lazily, so ``import ripplebench.adapters`` never needs a
product SDK. ``get_adapter("mem0", top_k=5)`` imports only the Mem0 module.
"""

from __future__ import annotations

from importlib import import_module

from ripplebench.adapters.base import AdapterUnavailable, MemoryAdapter, OutOfCredits, RetrievalResult

#: name -> "module:Class"
ADAPTERS: dict[str, str] = {
    # baselines
    "null": "ripplebench.adapters.baselines:NullAdapter",
    "full-context": "ripplebench.adapters.baselines:FullContextAdapter",
    "recency": "ripplebench.adapters.baselines:RecencyAdapter",
    "bm25": "ripplebench.adapters.baselines:BM25Adapter",
    # products
    "cognee": "ripplebench.adapters.cognee_adapter:CogneeAdapter",
    "mem0": "ripplebench.adapters.mem0_adapter:Mem0Adapter",
    "mem0-oss": "ripplebench.adapters.mem0_adapter:Mem0OSSAdapter",
    "zep": "ripplebench.adapters.zep_adapter:ZepAdapter",
    "backboard": "ripplebench.adapters.backboard_adapter:BackboardAdapter",
    "graphiti": "ripplebench.adapters.graphiti_adapter:GraphitiAdapter",
    "letta": "ripplebench.adapters.letta_adapter:LettaAdapter",
    "letta-selfhosted": "ripplebench.adapters.letta_adapter:LettaSelfHostedAdapter",
    "langmem": "ripplebench.adapters.langmem_adapter:LangMemAdapter",
    "a-mem": "ripplebench.adapters.amem_adapter:AMemAdapter",
    "memoryos": "ripplebench.adapters.memoryos_adapter:MemoryOSAdapter",
}


def adapter_class(name: str) -> type[MemoryAdapter]:
    try:
        path = ADAPTERS[name]
    except KeyError:
        known = ", ".join(sorted(ADAPTERS))
        raise KeyError(f"unknown adapter {name!r}; known adapters: {known}") from None
    module_name, _, class_name = path.partition(":")
    return getattr(import_module(module_name), class_name)


def get_adapter(name: str, **options) -> MemoryAdapter:
    """Build an adapter by registry name. Call ``.setup()`` before use."""
    return adapter_class(name)(**options)


__all__ = [
    "ADAPTERS",
    "AdapterUnavailable",
    "MemoryAdapter",
    "OutOfCredits",
    "RetrievalResult",
    "adapter_class",
    "get_adapter",
]
