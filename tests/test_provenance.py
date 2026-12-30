"""Every run says what it was: versions, models, prompt, data and code."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from butterflybench import provenance
from butterflybench.adapters.base import MemoryAdapter, RetrievalResult
from butterflybench.adapters.selfhosted import UsageCounter
from butterflybench.cli import main as cli_main
from butterflybench.readers import FunctionReader
from butterflybench.runner import RunConfig, merge_runs, publish, run_benchmark
from butterflybench.schema import DEFAULT_DATA, fingerprint, load_split

SCNS = load_split(DEFAULT_DATA, "mini")[:4]


class Product(MemoryAdapter):
    """A product whose every search costs a dime."""

    name = "product"
    packages = ("pytest", "not-an-installed-package")
    llm = "maker/model-1"

    def setup(self):
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "cost_usd": 0.0}

    def start_scenario(self, scenario):
        self.counter = UsageCounter.into(self)

    def ingest_session(self, session): ...

    def retrieve(self, question):
        self.counter.record({"model": self.llm, "provider": "HostCo", "usage": {"cost": 0.1}})
        return RetrievalResult(context="nothing")


def _run(tmp_path, run_id="r", scns=SCNS, adapter=None, **config):
    cfg = RunConfig(system="cognee", split="mini", reader="fake", run_id=run_id, dataset_sha256=fingerprint(SCNS), **config)
    reader = FunctionReader(lambda *a: "UNKNOWN", name="fake")
    return run_benchmark(adapter or Product(), scns, cfg, reader=reader, out_dir=tmp_path, log=lambda m: None)


def test_a_run_records_what_it_was(tmp_path):
    ran = _run(tmp_path)["provenance"]
    assert ran["versions"] == {"pytest": pytest.__version__}
    assert ran["llm"] == "maker/model-1"
    assert ran["llm_served"] == {"maker/model-1 (HostCo)": sum(len(s.probes) for s in SCNS)}
    assert ran["dataset_sha256"] == fingerprint(SCNS) != fingerprint(SCNS[:3])
    assert ran["reader"]["name"] == "fake" and len(ran["reader"]["prompt_sha256"]) == 64
    assert ran["method"] and ran["butterflybench_commit"]
    packages = json.loads((tmp_path / "r" / "environment.json").read_text())["packages"]
    assert packages["pytest"] == pytest.__version__
    assert (publish(tmp_path / "r", tmp_path / "published") / "environment.json").exists()


def test_shards_add_up_only_when_they_ran_the_same_thing(tmp_path):
    _run(tmp_path, "a", SCNS[:2])
    _run(tmp_path, "b", SCNS[2:])
    merged = merge_runs([tmp_path / "a", tmp_path / "b"], tmp_path / "ab")
    assert merged["provenance"]["llm_served"] == {"maker/model-1 (HostCo)": sum(len(s.probes) for s in SCNS)}
    other = Product()
    other.llm = "maker/model-2"
    _run(tmp_path, "c", SCNS[2:], other)
    with pytest.raises(provenance.Changed, match="llm"):
        merge_runs([tmp_path / "a", tmp_path / "c"], tmp_path / "ac")


def test_a_run_cannot_continue_with_another_model(tmp_path):
    _run(tmp_path, scns=SCNS[:2])
    other = Product()
    other.llm = "maker/model-2"
    with pytest.raises(provenance.Changed):
        _run(tmp_path, adapter=other)
    assert _run(tmp_path)["n_scenarios"] == 4  # the same setup carries on


def test_the_spending_limit_stops_a_run(tmp_path):
    first = 0.1 * len(SCNS[0].probes) - 0.05
    s = _run(tmp_path, max_cost_usd=first)
    assert (s["n_scenarios"], s["errors"]) == (1, 3)  # incomplete, so it can't be ranked


def test_a_git_install_shows_its_commit(monkeypatch):
    dist = SimpleNamespace(version="0.0.1", read_text=lambda name: json.dumps({"vcs_info": {"commit_id": "f303dfc71e07bdc7"}}))
    monkeypatch.setattr(provenance.importlib.metadata, "distribution", lambda name: dist)
    assert provenance.installed("agentic-memory") == {"agentic-memory": "0.0.1+git.f303dfc71e07"}


def test_every_product_names_its_packages():
    from butterflybench.adapters import ADAPTERS, adapter_class
    from butterflybench.leaderboard import BASELINES

    for name in set(ADAPTERS) - BASELINES - {"memoryos"}:  # MemoryOS is a git checkout
        assert adapter_class(name).packages, name


def test_cli_saves_the_fingerprint_of_the_whole_split(tmp_path):
    args = ["run", "--system", "bm25", "--split", "mini", "--answer-mode", "context", "--out", str(tmp_path)]
    assert cli_main([*args, "--run-id", "x", "--shard", "1/4"]) == 0
    s = json.loads((tmp_path / "x" / "summary.json").read_text())
    assert s["provenance"]["dataset_sha256"] == fingerprint(load_split(DEFAULT_DATA, "mini"))


def test_a_run_in_github_actions_links_its_log(monkeypatch):
    for k, v in {"GITHUB_SERVER_URL": "https://github.com", "GITHUB_REPOSITORY": "a/b", "GITHUB_RUN_ID": "7"}.items():
        monkeypatch.setenv(k, v)
    assert provenance.workflow_run() == "https://github.com/a/b/actions/runs/7"
    monkeypatch.delenv("GITHUB_RUN_ID")
    assert provenance.workflow_run() is None


def test_a_spending_limit_is_refused_when_the_cost_is_not_reported(tmp_path):
    product = Product()
    product.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    with pytest.raises(ValueError, match="credit limit"):
        _run(tmp_path, adapter=product, max_cost_usd=1.0)
    assert not (tmp_path / "r").exists()
