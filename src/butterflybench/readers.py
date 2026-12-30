"""Readers turn retrieved memory into a short answer.

Every memory system is scored with the same reader, so differences come from
what the system retrieved, not from which LLM wrote the answer.

Readers use the standard library only (urllib), so no SDK is required.

    BUTTERFLYBENCH_READER=openai:<model>      OPENAI_API_KEY (or LLM_API_KEY),
                                           optional OPENAI_BASE_URL
    BUTTERFLYBENCH_READER=anthropic:<model>   ANTHROPIC_API_KEY
    BUTTERFLYBENCH_READER=openrouter:<slug>   OPENROUTER_API_KEY, e.g. openrouter:openai/gpt-5-mini

A reasoning model's thinking counts against its output limit, and a model that
spends the whole limit thinking returns an empty answer. The limit is therefore
large (``BUTTERFLYBENCH_READER_MAX_TOKENS``, default 4096), an empty answer is asked
again with a larger one, and an answer that is still empty is recorded as blank
rather than as something the model said.

OpenRouter serves one model from many hosts. ``BUTTERFLYBENCH_READER_PROVIDER``
(comma-separated) pins the hosts, ``BUTTERFLYBENCH_READER_REASONING`` sets the
reasoning effort, and the hosts that answered are saved with the run.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Callable

from butterflybench.relay import OPENROUTER_URL

DEFAULT_READER = "openai:gpt-6-luna"
DEFAULT_MAX_TOKENS = 4096
MAX_TOKENS_CEILING = 16384
ATTEMPTS = 3  # tries per question before an empty answer is recorded as blank

SYSTEM_PROMPT = (
    "You are a personal assistant answering a question about the user, using the "
    "memory notes provided plus common knowledge. The notes come from earlier "
    "conversations and may include facts that have since changed; when notes "
    "conflict, go by the most recent one, and think about what a change implies for "
    "related facts. Give only the current answer, in a few words, with no "
    "explanation and without mentioning past values. If the question offers options, "
    "answer with one of them. If the current answer can't be worked out from the "
    "notes plus common knowledge (for example, an old detail no longer holds and the "
    "new one was never mentioned), answer exactly: UNKNOWN"
)


def max_tokens() -> int:
    """The reader's output limit for a first try."""
    return int(os.environ.get("BUTTERFLYBENCH_READER_MAX_TOKENS") or DEFAULT_MAX_TOKENS)


def build_prompt(question: str, context: str, persona: str, ask_date: str) -> str:
    ctx = context.strip() or "(no memories retrieved)"
    return (
        f"Today is {ask_date}. The user's name is {persona}.\n\n"
        f"<memory>\n{ctx}\n</memory>\n\n"
        f"Question from {persona}: {question}\nAnswer:"
    )


class Reader(ABC):
    name = "reader"
    #: Token counts the API reported, summed over the run.
    usage: dict
    #: Why the last answer ended ("stop", "length", ...), when the API says.
    finish_reason: str | None = None

    def _add_usage(self, prompt: int, completion: int, cost: float | None = None) -> None:
        u = self.__dict__.setdefault("usage", {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0})
        u["prompt_tokens"] += int(prompt or 0)
        u["completion_tokens"] += int(completion or 0)
        u["calls"] += 1
        if cost is not None:
            u["cost_usd"] = round(u.get("cost_usd", 0.0) + float(cost), 6)

    @abstractmethod
    def answer(self, question: str, context: str, persona: str, ask_date: str) -> str: ...

    def _ask(self, call: Callable[[int], tuple[str, str | None]]) -> str:
        """Run ``call(max_tokens) -> (text, finish_reason)`` until it returns text."""
        limit = max_tokens()
        for _ in range(ATTEMPTS):
            text, self.finish_reason = call(limit)
            if text:
                return text
            limit = max(limit, min(limit * 2, MAX_TOKENS_CEILING))
        return ""


class FunctionReader(Reader):
    """Wraps a plain function; used in tests."""

    def __init__(self, fn: Callable[[str, str, str, str], str], name: str = "function"):
        self.fn = fn
        self.name = name

    def answer(self, question, context, persona, ask_date):
        return self.fn(question, context, persona, ask_date)


def _post_json(url: str, payload: dict, headers: dict, retries: int = 4, timeout: int = 180) -> dict:
    data = json.dumps(payload).encode()
    last: Exception | None = None
    for attempt in range(retries):
        req = urllib.request.Request(url, data=data, headers={"content-type": "application/json", **headers})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read())
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in (408, 409, 429, 500, 502, 503, 504, 529):
                body = exc.read().decode(errors="replace")[:500]
                raise RuntimeError(f"reader HTTP {exc.code}: {body}") from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last = exc
        time.sleep(2**attempt)
    raise RuntimeError(f"reader request failed after {retries} tries: {last}")


class _HTTPReader(Reader):
    """Shared request handling: drop settings a model rejects, count tokens."""

    url: str
    headers: dict

    def __init__(self, model: str):
        self.model = model
        self._dropped: set[str] = set()

    def _send(self, payload: dict) -> dict:
        payload = {k: v for k, v in payload.items() if k not in self._dropped}
        try:
            return _post_json(self.url, payload, self.headers)
        except RuntimeError as exc:
            # Some models reject sampling settings; retry once without them.
            bad = [k for k in ("temperature", "max_completion_tokens") if k in str(exc) and k in payload]
            if not bad:
                raise
            self._dropped.update(bad)
            return _post_json(self.url, {k: v for k, v in payload.items() if k not in bad}, self.headers)


class OpenAIReader(_HTTPReader):
    """OpenAI's chat completions API, or any server that speaks it."""

    provider = "openai"

    def __init__(self, model: str):
        super().__init__(model)
        self.name = f"{self.provider}:{model}"
        self.key, self.base = self._credentials()
        self.url = f"{self.base}/chat/completions"
        self.headers = {"authorization": f"Bearer {self.key}"}

    def _credentials(self) -> tuple[str, str]:
        key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
        if not key:
            raise RuntimeError("openai reader needs OPENAI_API_KEY (or LLM_API_KEY)")
        return key, os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")

    def _extra(self) -> dict:
        return {}

    def answer(self, question, context, persona, ask_date):
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, context, persona, ask_date)},
        ]

        def call(max_tokens: int) -> tuple[str, str | None]:
            out = self._send({"model": self.model, "temperature": 0, "max_completion_tokens": max_tokens,
                              "messages": messages, **self._extra()})
            self.model_version = out.get("model", self.model)
            u = out.get("usage") or {}
            self._add_usage(u.get("prompt_tokens"), u.get("completion_tokens"), u.get("cost"))
            if out.get("provider"):
                hosts = self.__dict__.setdefault("providers", {})
                hosts[out["provider"]] = hosts.get(out["provider"], 0) + 1
            # A router can answer 200 with an error in place of the choices.
            choice = (out.get("choices") or [{}])[0]
            text = ((choice.get("message") or {}).get("content") or "").strip()
            return text, choice.get("finish_reason") or ("error" if out.get("error") else None)

        return self._ask(call)


class OpenRouterReader(OpenAIReader):
    provider = "openrouter"

    def _credentials(self) -> tuple[str, str]:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("openrouter reader needs OPENROUTER_API_KEY")
        return key, os.environ.get("BUTTERFLYBENCH_READER_BASE_URL") or OPENROUTER_URL

    def _extra(self) -> dict:
        extra: dict = {}
        hosts = [h.strip() for h in os.environ.get("BUTTERFLYBENCH_READER_PROVIDER", "").split(",") if h.strip()]
        if hosts:
            extra["provider"] = {"order": hosts, "allow_fallbacks": False}
        if os.environ.get("BUTTERFLYBENCH_READER_REASONING"):
            extra["reasoning"] = {"effort": os.environ["BUTTERFLYBENCH_READER_REASONING"]}
        return extra


class AnthropicReader(_HTTPReader):
    url = "https://api.anthropic.com/v1/messages"

    def __init__(self, model: str):
        super().__init__(model)
        self.name = f"anthropic:{model}"
        self.key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.key:
            raise RuntimeError("anthropic reader needs ANTHROPIC_API_KEY")
        self.headers = {"x-api-key": self.key, "anthropic-version": "2023-06-01"}

    def answer(self, question, context, persona, ask_date):
        messages = [{"role": "user", "content": build_prompt(question, context, persona, ask_date)}]

        def call(max_tokens: int) -> tuple[str, str | None]:
            out = self._send({"model": self.model, "max_tokens": max_tokens, "temperature": 0,
                              "system": SYSTEM_PROMPT, "messages": messages})
            self.model_version = out.get("model", self.model)
            u = out.get("usage") or {}
            self._add_usage(u.get("input_tokens"), u.get("output_tokens"))
            return "".join(b.get("text", "") for b in out.get("content", [])).strip(), out.get("stop_reason")

        return self._ask(call)


def get_reader(spec: str | None) -> Reader | None:
    """Build a reader from "provider:model". "none" means score context only."""
    spec = spec or os.environ.get("BUTTERFLYBENCH_READER") or DEFAULT_READER
    if spec == "none":
        return None
    provider, _, model = spec.partition(":")
    if not model:
        raise ValueError(f"reader must look like provider:model, got {spec!r}")
    if provider == "openai":
        return OpenAIReader(model)
    if provider == "anthropic":
        return AnthropicReader(model)
    if provider == "openrouter":
        return OpenRouterReader(model)
    raise ValueError(f"unknown reader provider {provider!r} (use openai, anthropic or openrouter)")
