"""What exactly ran: product versions, models, prompts, data and code.

``describe_run`` is saved in every run's summary under ``provenance``, and the
full list of installed packages goes to ``environment.json`` next to it. The
leaderboard refuses to rank a product whose run doesn't say what it was.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import subprocess
from collections import Counter
from pathlib import Path


class Changed(ValueError):
    """Two parts of one run didn't use the same product, models, data or code."""


ROOT = Path(__file__).resolve().parents[2]


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def installed(*names: str) -> dict[str, str]:
    """Version of each named distribution that is installed. A package installed
    from git gets its commit added, since its version number rarely changes."""
    out = {}
    for name in names:
        try:
            dist = importlib.metadata.distribution(name)
        except importlib.metadata.PackageNotFoundError:
            continue
        out[name] = dist.version
        commit = _git_origin(dist)
        if commit:
            out[name] += f"+git.{commit[:12]}"
    return out


def _git_origin(dist) -> str | None:
    try:
        info = json.loads(dist.read_text("direct_url.json") or "{}")
    except (ValueError, OSError):
        return None
    return (info.get("vcs_info") or {}).get("commit_id")


def environment() -> dict:
    """Python, platform and every installed package."""
    names = {d.metadata["Name"] for d in importlib.metadata.distributions() if d.metadata["Name"]}
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": dict(sorted(installed(*names).items(), key=lambda kv: kv[0].lower()))}


def git_commit(folder: str | Path = ROOT) -> str | None:
    """Commit of a git checkout, with "-dirty" when tracked files were changed."""
    def git(*args: str) -> str:
        return subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, check=True).stdout.strip()

    try:
        return git("rev-parse", "HEAD") + ("-dirty" if git("status", "--porcelain", "--untracked-files=no") else "")
    except (OSError, subprocess.CalledProcessError):
        return None


def workflow_run() -> str | None:
    """Address of the GitHub Actions run this is part of, where its log is."""
    env = [os.environ.get(k) for k in ("GITHUB_SERVER_URL", "GITHUB_REPOSITORY", "GITHUB_RUN_ID")]
    return "{}/{}/actions/runs/{}".format(*env) if all(env) else None


def method_fingerprint(adapter) -> str:
    """Changes when the code that drives the product changes: its adapter, what
    self-hosted adapters share, the reader, the relay and the runner. Runs with the same
    product versions but different driving code are not repeats of each other."""
    from butterflybench import readers, relay, runner
    from butterflybench.adapters import base, selfhosted

    modules = [inspect.getmodule(type(adapter)), base, selfhosted, readers, relay, runner]
    return sha256("\n".join(inspect.getsource(m) for m in modules))[:16]


def describe_reader(reader) -> dict | None:
    from butterflybench import readers

    if reader is None:
        return None
    return {
        "name": reader.name,
        "prompt_sha256": sha256(readers.SYSTEM_PROMPT + readers.build_prompt("{question}", "{context}", "{persona}", "{date}")),
        "max_tokens": readers.max_tokens(),
        "pinned_hosts": os.environ.get("BUTTERFLYBENCH_READER_PROVIDER") or None,
        "reasoning": os.environ.get("BUTTERFLYBENCH_READER_REASONING") or None,
    }


def describe_run(adapter, reader=None, dataset_sha256: str | None = None, relay=None) -> dict:
    from butterflybench.relay import MEMORY_MODEL

    about = adapter.describe()
    pinned = relay is not None and str(about.get("llm") or "").endswith(MEMORY_MODEL)
    return {
        **about,
        "llm_host": relay.host if pinned else None,
        "reader": describe_reader(reader),
        "dataset_sha256": dataset_sha256,
        "method": method_fingerprint(adapter),
        "butterflybench_commit": git_commit(),
        "workflow_run": workflow_run(),
    }


def merge(parts: list[dict]) -> dict | None:
    """One description for several parts of a run: its shards, or the workflow
    runs it was carried on in. Their served models add up and the addresses of
    their logs are listed; everything else has to be the same, or they weren't
    one run."""
    parts = [p for p in parts if p]
    if not parts:
        return None
    served: Counter = Counter()
    for p in parts:
        served.update(p.get("llm_served") or {})
    logs = list(dict.fromkeys(log for p in parts for log in p.get("workflow_runs") or [p.get("workflow_run")] if log))
    fixed = [{k: v for k, v in p.items() if k not in ("llm_served", "workflow_run", "workflow_runs")} for p in parts]
    differ = sorted(k for k in fixed[0] if any(p.get(k) != fixed[0][k] for p in fixed[1:]))
    if differ:
        raise Changed(f"its parts differ in {', '.join(differ)}")
    return {**fixed[0], "llm_served": dict(served), "workflow_run": logs[-1] if logs else None,
            **({"workflow_runs": logs} if len(logs) > 1 else {})}
