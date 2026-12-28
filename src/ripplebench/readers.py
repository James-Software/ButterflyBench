"""Readers turn retrieved memory into a short answer.

Every memory system is scored with the same reader, so differences come from
what the system retrieved, not from which LLM wrote the answer.

Readers use the standard library only (urllib), so no SDK is required.

    RIPPLEBENCH_READER=openai:<model>      OPENAI_API_KEY (or LLM_API_KEY),
                                           optional OPENAI_BASE_URL
    RIPPLEBENCH_READER=anthropic:<model>   ANTHROPIC_API_KEY
    RIPPLEBENCH_READER=openrouter:<slug>   OPENROUTER_API_KEY, e.g. openrouter:openai/gpt-5-mini
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from typing import Callable

DEFAULT_READER = "openai:gpt-6-luna"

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

    def _add_usage(self, prompt: int, completion: int) -> None:
        u = self.__dict__.setdefault("usage", {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0})
        u["prompt_tokens"] += int(prompt or 0)
        u["completion_tokens"] += int(completion or 0)
        u["calls"] += 1

    @abstractmethod
    def answer(self, question: str, context: str, persona: str, ask_date: str) -> str: ...


class FunctionReader(Reader):
    """Wraps a plain function; used in tests."""

    def __init__(self, fn: Callable[[str, str, str, str], str], name: str = "function"):
        self.fn = fn
        self.name = name

    def answer(self, question, context, persona, ask_date):
        return self.fn(question, context, persona, ask_date)


def _post_json(url: str, payload: dict, headers: dict, retries: int = 4, timeout: int = 60) -> dict:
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


class OpenAIReader(Reader):
    """OpenAI's chat completions API, or any server that speaks it."""

    provider = "openai"

    def __init__(self, model: str):
        self.model = model
        self.name = f"{self.provider}:{model}"
        self.key, self.base = self._credentials()
        self._dropped: set[str] = set()

    def _credentials(self) -> tuple[str, str]:
        key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
        if not key:
            raise RuntimeError("openai reader needs OPENAI_API_KEY (or LLM_API_KEY)")
        return key, os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")

    def answer(self, question, context, persona, ask_date):
        payload = {
            "model": self.model,
            "temperature": 0,
            "max_completion_tokens": int(os.environ.get("RIPPLEBENCH_READER_MAX_TOKENS", "200")),
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, context, persona, ask_date)},
            ],
        }
        for key in list(self._dropped):
            payload.pop(key, None)
        try:
            out = _post_json(f"{self.base}/chat/completions", payload, {"authorization": f"Bearer {self.key}"})
        except RuntimeError as exc:
            # Some models reject sampling settings; retry once without them.
            bad = [k for k in ("temperature", "max_completion_tokens") if k in str(exc) and k in payload]
            if not bad:
                raise
            self._dropped.update(bad)
            for k in bad:
                payload.pop(k)
            out = _post_json(f"{self.base}/chat/completions", payload, {"authorization": f"Bearer {self.key}"})
        self.model_version = out.get("model", self.model)
        u = out.get("usage") or {}
        self._add_usage(u.get("prompt_tokens"), u.get("completion_tokens"))
        return (out["choices"][0]["message"].get("content") or "").strip()


class OpenRouterReader(OpenAIReader):
    provider = "openrouter"

    def _credentials(self) -> tuple[str, str]:
        key = os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise RuntimeError("openrouter reader needs OPENROUTER_API_KEY")
        return key, "https://openrouter.ai/api/v1"


class AnthropicReader(Reader):
    def __init__(self, model: str):
        self.model = model
        self.name = f"anthropic:{model}"
        self.key = os.environ.get("ANTHROPIC_API_KEY")
        if not self.key:
            raise RuntimeError("anthropic reader needs ANTHROPIC_API_KEY")

    def answer(self, question, context, persona, ask_date):
        payload = {
            "model": self.model,
            "max_tokens": int(os.environ.get("RIPPLEBENCH_READER_MAX_TOKENS", "200")),
            "temperature": 0,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": build_prompt(question, context, persona, ask_date)}],
        }
        out = _post_json(
            "https://api.anthropic.com/v1/messages",
            payload,
            {"x-api-key": self.key, "anthropic-version": "2023-06-01"},
        )
        self.model_version = out.get("model", self.model)
        u = out.get("usage") or {}
        self._add_usage(u.get("input_tokens"), u.get("output_tokens"))
        return "".join(b.get("text", "") for b in out.get("content", [])).strip()


def get_reader(spec: str | None) -> Reader | None:
    """Build a reader from "provider:model". "none" means score context only."""
    spec = spec or os.environ.get("RIPPLEBENCH_READER") or DEFAULT_READER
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
