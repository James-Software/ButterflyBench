"""Adapter registry.

Adapters are imported lazily, so ``import butterflybench.adapters`` never needs a
product SDK. ``get_adapter("mem0", top_k=5)`` imports only the Mem0 module.
"""

from __future__ import annotations

from importlib import import_module

from butterflybench.adapters.base import AdapterUnavailable, MemoryAdapter, OutOfCredits, RetrievalResult

#: name -> "module:Class"
ADAPTERS: dict[str, str] = {
    # baselines
    "null": "butterflybench.adapters.baselines:NullAdapter",
    "full-context": "butterflybench.adapters.baselines:FullContextAdapter",
    "recency": "butterflybench.adapters.baselines:RecencyAdapter",
    "bm25": "butterflybench.adapters.baselines:BM25Adapter",
    "vector": "butterflybench.adapters.vector_adapter:VectorAdapter",
    # products
    "cognee": "butterflybench.adapters.cognee_adapter:CogneeAdapter",
    "mem0": "butterflybench.adapters.mem0_adapter:Mem0Adapter",
    "mem0-oss": "butterflybench.adapters.mem0_adapter:Mem0OSSAdapter",
    "zep": "butterflybench.adapters.zep_adapter:ZepAdapter",
    "graphiti": "butterflybench.adapters.graphiti_adapter:GraphitiAdapter",
    "letta": "butterflybench.adapters.letta_adapter:LettaAdapter",
    "letta-selfhosted": "butterflybench.adapters.letta_adapter:LettaSelfHostedAdapter",
    "langmem": "butterflybench.adapters.langmem_adapter:LangMemAdapter",
    "a-mem": "butterflybench.adapters.amem_adapter:AMemAdapter",
    "memoryos": "butterflybench.adapters.memoryos_adapter:MemoryOSAdapter",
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
