"""Readers turn retrieved memory into a short answer.

Every memory system is scored with the same reader, so differences come from
what the system retrieved, not from which LLM wrote the answer.

Readers use the standard library only (urllib), so no SDK is required.

    RIPPLEBENCH_READER=openai:<model>      OPENAI_API_KEY (or LLM_API_KEY),
                                           optional OPENAI_BASE_URL
    RIPPLEBENCH_READER=anthropic:<model>   ANTHROPIC_API_KEY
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
    "You are a personal assistant answering a question about the user, using only "
    "the memory notes provided. The notes come from earlier conversations and may "
    "include facts that have since changed; when notes conflict, go by the most "
    "recent one, and think about what a change implies for related facts. "
    "Answer in a few words, with no explanation. If the notes do not tell you the "
    "answer, or a fact may no longer be true and the new value was never given, "
    "answer exactly: UNKNOWN"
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
    def __init__(self, model: str):
        self.model = model
        self.name = f"openai:{model}"
        self.key = os.environ.get("OPENAI_API_KEY") or os.environ.get("LLM_API_KEY")
        if not self.key:
            raise RuntimeError("openai reader needs OPENAI_API_KEY (or LLM_API_KEY)")
        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")

    def answer(self, question, context, persona, ask_date):
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, context, persona, ask_date)},
            ],
        }
        out = _post_json(f"{self.base}/chat/completions", payload, {"authorization": f"Bearer {self.key}"})
        return (out["choices"][0]["message"].get("content") or "").strip()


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
            "max_tokens": 200,
            "system": SYSTEM_PROMPT,
            "messages": [{"role": "user", "content": build_prompt(question, context, persona, ask_date)}],
        }
        out = _post_json(
            "https://api.anthropic.com/v1/messages",
            payload,
            {"x-api-key": self.key, "anthropic-version": "2023-06-01"},
        )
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
    raise ValueError(f"unknown reader provider {provider!r} (use openai or anthropic)")
