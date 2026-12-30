"""Shared plumbing for adapters that run a product's open-source engine in-process.

Two things are kept identical across every self-hosted system so that scores
differ only by memory design:

* **LLM**: OpenRouter's OpenAI-compatible API (``https://openrouter.ai/api/v1``),
  key in ``OPENROUTER_API_KEY``, model picked by the adapter option
  ``llm="openrouter:<slug>"`` (or env ``BUTTERFLYBENCH_LLM`` as the default).
* **Embeddings**: the same local fastembed model Cognee uses,
  ``perplexity-ai/pplx-embed-v1-0.6b`` (1024 dims, ~0.7 GB download on first
  use, no key). fastembed does not list that model, so it is registered here
  exactly the way cognee 1.6.19 registers it
  (``cognee/infrastructure/databases/vector/embeddings/fastembed_models.py``).

Nothing here imports a product SDK; ``fastembed`` is imported only when an
embedder is first used.
"""

from __future__ import annotations

import os
import threading

from butterflybench.adapters.cognee_adapter import LOCAL_EMBEDDINGS
from butterflybench.relay import openrouter_url

PPLX_EMBED_MODEL = LOCAL_EMBEDDINGS["EMBEDDING_MODEL"]  # "perplexity-ai/pplx-embed-v1-0.6b"
PPLX_EMBED_DIMS = int(LOCAL_EMBEDDINGS["EMBEDDING_DIMENSIONS"])  # 1024
FALLBACK_EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # 384 dims, in fastembed's own list

__all__ = [
    "openrouter_url",
    "PPLX_EMBED_MODEL",
    "PPLX_EMBED_DIMS",
    "FALLBACK_EMBED_MODEL",
    "resolve_llm",
    "register_pplx_embed",
    "embedding_dims",
    "LocalEmbedder",
    "UsageCounter",
    "count_served",
]


def resolve_llm(options: dict, adapter_name: str) -> str:
    """Return the OpenRouter model slug from ``llm=`` or ``BUTTERFLYBENCH_LLM``, or ""."""
    llm = options.get("llm") or os.environ.get("BUTTERFLYBENCH_LLM") or ""
    if not llm:
        return ""
    if not llm.startswith("openrouter:") or not llm.split(":", 1)[1].strip():
        raise ValueError(f"{adapter_name} llm must look like 'openrouter:<model slug>', not {llm!r}")
    return llm.split(":", 1)[1].strip()


def register_pplx_embed() -> None:
    """Teach fastembed about pplx-embed (no-op when it, or cognee, already did)."""
    from fastembed import TextEmbedding  # noqa: PLC0415
    from fastembed.common.model_description import ModelSource, PoolingType  # noqa: PLC0415

    if any(m["model"] == PPLX_EMBED_MODEL for m in TextEmbedding.list_supported_models()):
        return
    # Same arguments as cognee 1.6.19, so the vectors are the same.
    TextEmbedding.add_custom_model(
        model=PPLX_EMBED_MODEL,
        sources=ModelSource(hf=PPLX_EMBED_MODEL),
        dim=PPLX_EMBED_DIMS,
        model_file="onnx/model_quantized.onnx",
        additional_files=["onnx/model_quantized.onnx_data"],
        size_in_gb=0.71,
        pooling=PoolingType.DISABLED,
        output_name="pooler_output",
        normalization=True,
        license="mit",
        description="Text embeddings, multilingual, 32000 input tokens, no prefix needed, 2026",
    )


def embedding_dims(model: str) -> int:
    """Vector size of a fastembed model (registering pplx-embed first if needed)."""
    if model == PPLX_EMBED_MODEL:
        return PPLX_EMBED_DIMS
    from fastembed import TextEmbedding  # noqa: PLC0415

    for m in TextEmbedding.list_supported_models():
        if m["model"] == model:
            return int(m["dim"])
    raise ValueError(f"fastembed does not know the embedding model {model!r}")


class LocalEmbedder:
    """A lazily loaded, thread-safe fastembed ``TextEmbedding``."""

    def __init__(self, model: str = PPLX_EMBED_MODEL):
        self.model = model
        self.dims = embedding_dims(model)
        self._te = None
        self._lock = threading.Lock()

    def _load(self):
        if self._te is None:
            with self._lock:
                if self._te is None:
                    if self.model == PPLX_EMBED_MODEL:
                        register_pplx_embed()
                    from fastembed import TextEmbedding  # noqa: PLC0415

                    self._te = TextEmbedding(model_name=self.model)
        return self._te

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        te = self._load()
        with self._lock:  # onnxruntime sessions are not re-entrant across threads
            return [[float(x) for x in v] for v in te.embed(list(texts))]


def count_served(served: dict[str, int], response) -> None:
    """Note which model, on which host, a chat completion came from. OpenRouter
    names both, and one model slug can be served by many hosts."""
    get = response.get if isinstance(response, dict) else (lambda k: getattr(response, k, None))
    model, host = get("model"), get("provider")
    if isinstance(model, str) and model:
        key = f"{model} ({host})" if isinstance(host, str) and host else model
        served[key] = served.get(key, 0) + 1


class UsageCounter:
    """Token and cost totals of OpenAI-compatible chat completions.

    ``record`` takes a ``ChatCompletion`` (or anything with ``.usage``). The
    cost comes from OpenRouter's ``usage.cost`` field when the response has it.
    """

    def __init__(self):
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "cost_usd": 0.0}
        self.served: dict[str, int] = {}
        self._lock = threading.Lock()

    @classmethod
    def into(cls, adapter) -> UsageCounter:
        """A counter that adds straight into an adapter's ``usage`` and ``llm_served``."""
        counter = cls()
        counter.usage, counter.served = adapter.usage, adapter.llm_served
        return counter

    def record(self, response) -> None:
        u = getattr(response, "usage", None)
        if u is None and isinstance(response, dict):
            u = response.get("usage")
        get = u.get if isinstance(u, dict) else (lambda k, d=None: getattr(u, k, d))
        with self._lock:
            self.usage["calls"] += 1
            count_served(self.served, response)
            if u is None:
                return
            self.usage["prompt_tokens"] += int(get("prompt_tokens", 0) or 0)
            self.usage["completion_tokens"] += int(get("completion_tokens", 0) or 0)
            cost = get("cost", None)
            if cost is None and not isinstance(u, dict):
                cost = (getattr(u, "model_extra", None) or {}).get("cost")
            if cost:
                self.usage["cost_usd"] = round(self.usage["cost_usd"] + float(cost), 6)
