"""Build the leaderboard from published runs.

``build_board`` turns ``leaderboard/runs/*`` into one structure, ``render``
writes it as LEADERBOARD.md, and the website reads the same structure from
``leaderboard/board.json``, so the two always agree.

What gets ranked:
  - Only memory products, against each other, on the same questions answered by
    the same reader.
  - Only on splits whose conversations are longer than the memory budget. On a
    short conversation a system can hand all of it back, so the score mostly
    measures the reader.
  - Only complete runs on the current dataset with (almost) no blank answers.
  - Only runs that recorded which version of the product ran, and self-hosted
    products only on the benchmark's own LLM (``MEMORY_LLM``).

Running the same product again adds to its entry. Its runs with the same
versions, options and driving code are scored together, and none can be left
out: a run is only replaced by one of a newer version.

A system's rank is 1 + the number of systems that score clearly higher, meaning
the 95% interval of their paired difference excludes 0. Systems the data can't
tell apart share a rank.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from butterflybench.readers import SYSTEM_PROMPT
from butterflybench.relay import MEMORY_HOST, MEMORY_MODEL, host_for
from butterflybench.runner import (
    ANSWERS,
    CHARS_PER_TOKEN,
    DEFAULT_CONTEXT_BUDGETS,
    MEMORY_BUDGET,
    RECORDS,
    load_records,
)
from butterflybench.schema import DEFAULT_DATA, SCHEMA_VERSION, SPLITS, fingerprint, load_split
from butterflybench.scoring import BOOTSTRAP_ITERS, FAMILIES, bootstrap_ci, effort, family, paired_difference

DISPLAY_NAMES = {
    "null": "No memory", "full-context": "Full conversation", "recency": "Recent turns",
    "bm25": "Keyword search (BM25)", "vector": "Search by meaning (embeddings)", "cognee": "Cognee", "mem0": "Mem0", "mem0-oss": "Mem0",
    "zep": "Zep", "graphiti": "Graphiti", "letta": "Letta", "letta-selfhosted": "Letta V1 server",
    "langmem": "LangMem", "a-mem": "A-MEM", "memoryos": "MemoryOS",
}
# Options that don't change which system variant ran (the model shows in its own column).
_HIDDEN_OPTIONS = {"llm", "run_id", "start_server"}

BASELINES = {"null", "recency", "bm25", "vector", "full-context"}
CEILINGS = {"full-context"}
PLAIN_SEARCH = "vector"  # searches the conversation itself: what a product has to beat to be worth running
HOSTED = {"mem0", "zep", "letta"}

# The LLM that self-hosted products run on, so that they differ only in how they
# remember. A dated model, because an undated name can change underneath a run,
# on one host (MEMORY_HOST), because hosts run it at different precisions.
MEMORY_LLM = f"openrouter:{MEMORY_MODEL}"
# No product, adapter or reader sets a thinking level, so every call gets the model's
# default, which OpenRouter lists as its `default_effort`.
MEMORY_THINKING = "high"
PER_SESSIONS = 1000  # cost and tokens are shown per this many sessions stored
MAX_BLANK_SHARE = 0.01  # a run with more blank answers than this says too little about its memory
SPLIT_ORDER = ("long", "tiebreak", "test", "all", "handwritten", "dev", "mini")
FAMILY_LABELS = {"direct": "Changed", "ripple": "Follows", "invalidated": "Now unknown", "stable": "Unrelated",
                 "reversal": "Called off"}


# ---------------------------------------------------------------- one run


def display_name(system: str) -> str:
    return DISPLAY_NAMES.get(system, system)


def variant(s: dict) -> str:
    """Adapter options that define which variant of a system ran."""
    opts = {k: v for k, v in (s.get("adapter_options") or {}).items() if k not in _HIDDEN_OPTIONS}
    return ", ".join(f"{k}={v}" for k, v in sorted(opts.items()))


def label(s: dict) -> str:
    """Display name plus any variant-defining adapter options."""
    v = variant(s)
    return f"{display_name(s['system'])} ({v})" if v else display_name(s["system"])


def category(s: dict) -> str:
    """"method" for generic approaches (no memory, recency, keyword search, full
    conversation); "branded" for named memory products."""
    return "method" if s["system"] in BASELINES else "branded"


def is_ceiling(s: dict) -> bool:
    """Full conversation is the reference ceiling, not a ranked entry."""
    return s["system"] in CEILINGS


def kind(s: dict) -> str:
    """method, self-hosted (open source, run on the benchmark machine) or hosted (vendor API)."""
    system = s["system"]
    if system in BASELINES:
        return "method"
    if system in HOSTED or (s.get("adapter_options") or {}).get("mode") == "cloud":
        return "hosted"
    return "self-hosted"


def collect(runs_dir: str | Path) -> list[dict]:
    """Every run's summary, with its folder under ``_dir``."""
    out = []
    for f in sorted(Path(runs_dir).glob("*/summary.json")):
        s = json.loads(f.read_text())
        s.setdefault("run_id", f.parent.name)
        s["_dir"] = f.parent
        out.append(s)
    return out


def _records(s: dict) -> list[dict] | list[list[dict]]:
    """A run's answers, or one list per run for an entry made of several."""
    if "_records" not in s:
        d = s.get("_dir")
        s["_records"] = [] if d is None else (load_records(d / ANSWERS) or load_records(d / RECORDS))
    return s["_records"]


def _answered(s: dict) -> bool:
    return s.get("answer_mode") in ("reader", "native")


def _reader(s: dict) -> str:
    return s.get("reader") or "none" if s.get("answer_mode") == "reader" else "the system itself"


def _llm(s: dict) -> str | None:
    """The model the product's own calls went to, as a reader-style name."""
    llm = (s.get("provenance") or {}).get("llm")
    return f"openrouter:{llm}" if llm and kind(s) == "self-hosted" and not llm.startswith("openrouter:") else llm


def _run(s: dict) -> dict:
    return {"run_id": s["run_id"], "score": s.get("butterfly_score"), "log": (s.get("provenance") or {}).get("workflow_run")}


def _used(s: dict, facts: dict) -> dict | None:
    """What a run's own LLM calls used, and the stories and sessions that covers."""
    if s.get("finished_use"):
        return s["finished_use"]
    split = facts.get(s["split"]) or {}
    if (s.get("dataset_version"), s.get("n_scenarios")) != (SCHEMA_VERSION, split.get("n_scenarios")):
        return None
    # The total of a run that was carried on includes stories that were dropped partway.
    if (s.get("provenance") or {}).get("workflow_runs"):
        return None
    return {**(s.get("adapter_usage") or {}), "n_scenarios": s["n_scenarios"], "n_sessions": split["n_sessions"]}


def ai_use(s: dict, facts: dict) -> dict | None:
    """Dollars and tokens of the product's own LLM calls per ``PER_SESSIONS`` sessions."""
    if category(s) == "method":
        return {"n_scenarios": s.get("n_scenarios"), "cost_usd": 0.0, "tokens_read": 0, "tokens_written": 0}
    used = [u for u in (_used(r, facts) for r in s.get("_repeats") or [s]) if u]
    if not used:
        return None

    def rate(key: str) -> float | None:
        if any(u.get(key) is None for u in used):
            return None
        return PER_SESSIONS * sum(u[key] for u in used) / sum(u["n_sessions"] for u in used)

    cost = rate("cost_usd")
    # A vendor's API doesn't report the tokens its own memory used.
    read, written = (None, None) if kind(s) == "hosted" else (rate("prompt_tokens"), rate("completion_tokens"))
    if cost is None and read is None:
        return None
    return {"n_scenarios": min(u["n_scenarios"] for u in used), "cost_usd": None if cost is None else round(cost, 4),
            "tokens_read": None if read is None else round(read), "tokens_written": None if written is None else round(written)}


def entry(s: dict, facts: dict) -> dict:
    """The fields of a run that the leaderboard and website show."""
    o = s.get("overall") or {}
    out = {
        "system": s["system"], "name": display_name(s["system"]), "variant": variant(s), "type": kind(s),
        "run_id": s["run_id"], "split": s["split"], "n_scenarios": s.get("n_scenarios"), "n_probes": s.get("n_probes"),
    }
    if s.get("cannot_run"):
        return {**out, "cannot_run": True, "status": s.get("status")}
    if _answered(s):
        out |= {
            "reader": _reader(s), "score": s.get("butterfly_score"), "ci95": s.get("butterfly_score_ci95"),
            "families": s.get("family_scores") or {}, "ripple_by_hop": s.get("ripple_by_hop") or {},
            "stale_rate": o.get("stale_rate"), "blank_answers": s.get("blank_answers"),
        }
    return {**out, "evidence_recall": o.get("evidence_recall"), "stale_contamination": o.get("stale_contamination"),
            "effort": s.get("effort") or {}, "machine": s.get("machine"), "ai_use": ai_use(s, facts),
            "versions": (s.get("provenance") or {}).get("versions") or {}, "llm": _llm(s),
            "runs": s.get("_runs") or [_run(s)]}


# ---------------------------------------------------------------- the board


def dataset_facts(data: str | Path) -> dict:
    """Size and conversation length of every split, read from the dataset."""
    out = {}
    for split in (*SPLITS, "all"):
        try:
            scns = load_split(data, split)
        except FileNotFoundError:
            continue
        families = Counter(family({"update_style": s.update_style, "kind": p.kind, "hop": p.hop}) for s in scns for p in s.probes)
        lengths = sorted(sum(len(x.transcript()) for x in s.sessions) // CHARS_PER_TOKEN for s in scns)
        out[split] = {
            "n_scenarios": len(scns), "n_probes": sum(len(s.probes) for s in scns),
            "families": {k: families[k] for k in FAMILIES},
            "n_sessions": sum(len(s.sessions) for s in scns),
            "words_per_session": round(sum(len(t.content.split()) for s in scns for x in s.sessions for t in x.turns)
                                       / sum(len(s.sessions) for s in scns)),
            "tokens_min": lengths[0], "tokens_median": lengths[len(lengths) // 2],
            # Ranked only when no conversation fits in the memory budget.
            "ranked": lengths[0] > MEMORY_BUDGET,
            "sha256": fingerprint(scns),
        }
    return out


def problems(s: dict, facts: dict) -> list[str]:
    """Why a run can't be compared with the others on its split (empty = it can)."""
    version = s.get("dataset_version") or "0.1"
    if version != SCHEMA_VERSION:
        out = [f"run on dataset v{version}"]
    else:
        out = []
        want = facts.get(s["split"])
        if want is None:
            out.append(f"unknown split {s['split']}")
        elif s.get("errors") or (s.get("n_scenarios"), s.get("n_probes")) != (want["n_scenarios"], want["n_probes"]):
            out.append(f"{s.get('n_scenarios')} of {want['n_scenarios']} scenarios finished")
        budget = DEFAULT_CONTEXT_BUDGETS.get(s["split"])
        if not is_ceiling(s) and s.get("context_budget") != budget:
            out.append(f"memory budget {s.get('context_budget') or 'off'}, not {budget or 'off'}")
        ran = s.get("provenance") or {}
        if want and ran.get("dataset_sha256") not in (None, want["sha256"]):
            out.append("run on different story files")
        if category(s) == "branded" and not ran.get("versions"):
            out.append("doesn't record which version ran")
        if kind(s) == "self-hosted" and _llm(s) not in (None, MEMORY_LLM):
            out.append(f"its memory ran on {_llm(s)}, not {MEMORY_LLM}")
        elif kind(s) == "self-hosted" and _llm(s) and ran.get("llm_host") != host_for(s["split"]):
            out.append(f"its LLM was served by {ran.get('llm_host') or 'any host'}, not {host_for(s['split'])}")
    blanks = s.get("blank_answers") or 0
    if blanks > MAX_BLANK_SHARE * (s.get("n_probes") or 1):
        out.append(f"{blanks} of {s['n_probes']} answers came back blank")
    if _answered(s) and not s.get("cannot_run") and s.get("butterfly_score") is None:
        out.append("no ButterflyScore (a question family is missing)")
    return out


def _same_setup(s: dict) -> tuple:
    """What has to match for two runs of one system variant to be repeats."""
    ran = s.get("provenance") or {}
    return (json.dumps(ran.get("versions") or {}, sort_keys=True), ran.get("method"), _llm(s), ran.get("llm_host"), bool(s.get("cannot_run")))


def _latest(runs: list[dict]) -> tuple[list[dict], list[dict]]:
    """One entry per system variant, made of every run of its newest setup, and
    the older runs that it replaces."""
    variants: dict[str, list[dict]] = {}
    for s in sorted(runs, key=lambda s: (s.get("finished_at") or "", s["run_id"])):
        variants.setdefault(f"{s['system']}|{variant(s)}", []).append(s)
    keep, old = [], []
    for group in variants.values():
        # A full conversation that was allowed to run beats one that wasn't.
        newest = next((s for s in reversed(group) if not s.get("cannot_run")), group[-1])
        recorded = bool((newest.get("provenance") or {}).get("method"))
        same = [s for s in group if s is newest or (recorded and _same_setup(s) == _same_setup(newest))]
        old += [s for s in group if not any(s is x for x in same)]
        keep.append(_together(same))
    return keep, old


def _together(runs: list[dict]) -> dict:
    """Several runs of one setup as a single entry: the mean of their results."""
    newest = runs[-1]
    if len(runs) == 1 or not _answered(newest):
        return newest
    records = [_records(s) for s in runs]
    if not all(records):
        raise ValueError(f"repeats of {newest['run_id']} can't be combined: publish every run's answers (butterflybench publish)")

    def mean(field: str) -> dict:
        """Average a dict of numbers, leaving out what some run doesn't have."""
        dicts = [s.get(field) or {} for s in runs]
        return {k: round(sum(d[k] for d in dicts) / len(dicts), 4) for k, v in dicts[-1].items()
                if isinstance(v, (int, float)) and all(isinstance(d.get(k), (int, float)) for d in dicts)}

    return {**newest, **{k: mean(k) for k in ("overall", "family_scores", "ripple_by_hop", "adapter_usage")},
            "butterfly_score": round(sum(s["butterfly_score"] for s in runs) / len(runs), 4),
            "butterfly_score_ci95": bootstrap_ci(records), "effort": effort([r for recs in records for r in recs]),
            "blank_answers": sum(s.get("blank_answers") or 0 for s in runs), "_records": records,
            "_runs": [_run(s) for s in runs], "_repeats": runs}


def _rank(products: list[dict], facts: dict) -> tuple[list[dict], list[dict]]:
    """Entries with ranks, best first, and every pairwise comparison. One product alone has no rank."""
    products = sorted(products, key=lambda s: -s["butterfly_score"])
    beaten: Counter = Counter()
    pairs = []
    for i, a in enumerate(products):
        for b in products[i + 1:]:
            d = paired_difference(_records(a), _records(b))
            if d is None:
                raise ValueError(f"{a['run_id']} and {b['run_id']} can't be compared: publish both runs' answers "
                                 "(butterflybench publish)")
            pairs.append({"a": label(a), "b": label(b), **d})
            if d["separable"]:
                beaten[(b if d["difference"] > 0 else a)["run_id"]] += 1
    return [{"rank": 1 + beaten[s["run_id"]] if pairs else None, **entry(s, facts)} for s in products], pairs


def _against_search(products: list[dict], methods: list[dict]) -> list[dict]:
    """Every product, best first, minus plain search on the same stories."""
    search = next((s for s in methods if s["system"] == PLAIN_SEARCH), None)
    if search is None:
        return []
    products = sorted(products, key=lambda s: -s["butterfly_score"])
    found = [(label(s), paired_difference(_records(s), _records(search))) for s in products]
    return [{"a": name, "b": label(search), **d} for name, d in found if d]


def final_ranking(tracks: list[dict]) -> list[dict]:
    """One ranking from the ``long`` split and the tiebreaker, best first.

    Two products that were both in the tiebreaker are ordered by it alone, and
    every other pair by the ``long`` split. Each entry says which split its
    score comes from."""
    found = {t["split"]: t for t in reversed(tracks) if t["ranked"] and t["reader"] == MEMORY_LLM}
    main, again = found.get("long"), found.get("tiebreak")
    if main is None or not main["comparisons"]:
        return []
    shown = {_full_name(e): (e, "long") for e in main["products"]}
    clear = {frozenset((p["a"], p["b"])): p for p in main["comparisons"]}
    if again:
        shown |= {_full_name(e): (e, "tiebreak") for e in again["products"] if _full_name(e) in shown}
        clear |= {frozenset((p["a"], p["b"])): p for p in again["comparisons"]}
    beaten = Counter(p["b"] if p["difference"] > 0 else p["a"] for p in clear.values() if p["separable"])
    out = [{"name": name, "rank": 1 + beaten[name], "score": e["score"], "split": split, "run_id": e["run_id"]}
           for name, (e, split) in shown.items()]
    return sorted(out, key=lambda r: (r["rank"], -r["score"]))


def build_board(runs: list[dict], data: str | Path = DEFAULT_DATA) -> dict:
    """Everything LEADERBOARD.md and the website show."""
    from butterflybench.floors import floors, rule_scores

    facts = dataset_facts(data)
    excluded, good = [], []
    for s in runs:
        why = problems(s, facts)
        (excluded.append((s, why)) if why else good.append(s))

    def order(split: str) -> int:
        return SPLIT_ORDER.index(split) if split in SPLIT_ORDER else len(SPLIT_ORDER)

    tracks = []
    for split, reader in sorted({(s["split"], _reader(s)) for s in good if _answered(s)}, key=lambda k: (order(k[0]), k)):
        rows, old = _latest([s for s in good if _answered(s) and (s["split"], _reader(s)) == (split, reader)])
        excluded += [(s, ["replaced by a newer version"]) for s in old]
        ceilings = [s for s in rows if is_ceiling(s)]
        products = [s for s in rows if category(s) == "branded"]
        methods = sorted((s for s in rows if category(s) == "method" and not is_ceiling(s)), key=lambda s: -s["butterfly_score"])
        ranked = facts[split]["ranked"]
        if ranked:
            entries, pairs = _rank(products, facts)
        else:
            entries, pairs = [entry(s, facts) for s in sorted(products, key=lambda s: -s["butterfly_score"])], []
        tracks.append({
            "split": split, "reader": reader, "ranked": ranked, **{k: v for k, v in facts[split].items() if k != "ranked"},
            "ceiling": entry(ceilings[0], facts) if ceilings else None, "products": entries,
            "methods": [entry(s, facts) for s in methods], "comparisons": pairs,
            "against_search": _against_search(products, methods) if ranked else [],
            "references": floors(load_split(data, split)),
        })

    retrieval = []
    for split in sorted({s["split"] for s in good if not _answered(s)}, key=order):
        rows, old = _latest([s for s in good if not _answered(s) and s["split"] == split])
        excluded += [(s, ["replaced by a newer version"]) for s in old]
        ceilings = [s for s in rows if is_ceiling(s)]
        rest = sorted((s for s in rows if not is_ceiling(s)), key=lambda s: -(s["overall"].get("evidence_recall") or 0))
        retrieval.append({"split": split, "ceiling": entry(ceilings[0], facts) if ceilings else None,
                          "entries": [entry(s, facts) for s in rest]})

    excluded.sort(key=lambda x: (order(x[0]["split"]), not _answered(x[0]), -(x[0].get("butterfly_score") or 0), x[0]["run_id"]))
    return {
        "dataset_version": SCHEMA_VERSION, "memory_llm": MEMORY_LLM, "memory_thinking": MEMORY_THINKING, "memory_host": MEMORY_HOST, "memory_budget": MEMORY_BUDGET,
        "per_sessions": PER_SESSIONS, "max_blank_share": MAX_BLANK_SHARE,
        "bootstrap_samples": BOOTSTRAP_ITERS, "reader_prompt": SYSTEM_PROMPT, "splits": facts,
        # What fixed answering rules score on the ranked questions.
        "rules": next((rule_scores(load_split(data, k)) for k, v in facts.items() if v["ranked"]), {}),
        "ranking": final_ranking(tracks),
        "tracks": tracks,
        "retrieval": retrieval,
        "not_compared": [{**entry(s, facts), "answer_mode": s.get("answer_mode"), "dataset_version": s.get("dataset_version") or "0.1",
                          "why": why} for s, why in excluded if not s.get("cannot_run")],
    }


# ---------------------------------------------------------------- markdown


def _pct(x) -> str:
    # The nudge rounds halves up, as the website does.
    return "–" if x is None else f"{100 * x + 1e-9:.1f}"


def _num(x, spec: str = ",") -> str:
    return "–" if x is None else format(x, spec)


def _millions(x) -> str:
    return "–" if x is None else f"{x / 1e6:.1f}M" if x >= 1e5 else f"{x:,}"


def _table(head: list[str], rows: list[list]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head),
            *("| " + " | ".join(str(c) for c in r) + " |" for r in rows), ""]


def _full_name(e: dict) -> str:
    return f"{e['name']} ({e['variant']})" if e.get("variant") else e["name"]


def _score(e: dict) -> str:
    if e.get("cannot_run"):
        return "can't run"
    ci = e.get("ci95")
    return f"**{_pct(e.get('score'))}**" + (f" ({_pct(ci[0])}–{_pct(ci[1])})" if ci else "")


def _dollars(e: dict) -> str:
    cost = (e.get("ai_use") or {}).get("cost_usd")
    return "–" if cost is None else "<$0.01" if 0 < cost < 0.01 else f"${cost:.2f}"


INTRO = (
    "ButterflyScore is the mean of five scores out of 100: the changed fact itself, facts whose new value *follows* "
    "from it, facts it makes *unknown*, facts it leaves alone (*unrelated*), and dependent facts when a change is "
    "*called off*. Forced-choice questions are corrected for guessing, so a coin flip scores 0 on them. "
    "Brackets show the 95% interval over scenarios. *AI cost* is what a product's own LLM calls cost per "
    f"{PER_SESSIONS:,} sessions it stores, and is not part of the score."
)

REFERENCES = {
    "root-only": "Remembers everything it was told, works out nothing",
    "never-update": "Never updates anything",
    "cautious-guesser": "Answers \"unknown\" to every fact that depends on the change, or guesses between options",
    "always-unknown": "Always answers \"unknown\"",
}


def _pair(p: dict) -> list[str]:
    return [f"{p['a']} − {p['b']}", f"{100 * p['difference']:+.1f} ({100 * p['ci95'][0]:+.1f} to {100 * p['ci95'][1]:+.1f})",
            "yes" if p["separable"] else "no"]


def _track(t: dict) -> list[str]:
    name = f"{t['split']} split, answered by {t['reader']}"
    lines = [f"## {'Compared' if t['ranked'] else 'Not ranked'}: {name}", ""]
    size = f"{t['n_scenarios']} scenarios, {t['n_probes']:,} questions, conversations of about {t['tokens_median']:,} tokens."
    if t["ranked"]:
        lines += [f"{size} A system may show the reader at most {MEMORY_BUDGET:,} tokens of memory. Rank is 1 plus the "
                  "number of products that score clearly higher (95% interval of the paired difference excludes 0), so "
                  "products the data can't tell apart share a rank. Self-hosted products and the reader use the "
                  f"model's default thinking level, {MEMORY_THINKING}.", ""]
    else:
        lines += [f"{size} These conversations fit inside the {MEMORY_BUDGET:,}-token memory budget, so a system can hand "
                  "back all of one. Use this split to check a setup, not to compare products.", ""]
    head = ["System", "Type", "ButterflyScore", "AI cost", *FAMILY_LABELS.values(), "Stale answers"]

    def row(e: dict) -> list:
        fam = e.get("families") or {}
        return [_full_name(e), e["type"], _score(e), _dollars(e), *(_pct(fam.get(k)) for k in FAMILIES), _pct(e.get("stale_rate"))]

    if t["products"]:
        if t["ranked"]:
            if len(t["products"]) == 1:
                lines += ["**One product has a complete run, so there is no rank yet.**", ""]
            lines += _table(["Rank", *head], [[_num(e["rank"]), *row(e)] for e in t["products"]])
        else:
            lines += _table(head, [row(e) for e in t["products"]])
    else:
        lines += ["No memory product has a complete run here yet.", ""]
    refs = [row(e) for e in ([t["ceiling"]] if t["ceiling"] else []) + t["methods"]]
    refs += [[text, "reference", f"**{_pct(t['references'][key])}**"] + ["–"] * (len(head) - 3)
             for key, text in REFERENCES.items()]
    lines += ["For reference:", "", *_table(head, refs)]
    if t["comparisons"]:
        lines += ["Paired differences:", "", *_table(
            ["Comparison", "Difference (95% interval)", "Clear?"],
            [_pair(p) for p in t["comparisons"]])]
    if t["against_search"]:
        lines += ["Each product against plain search, which looks through the conversation itself and makes no LLM calls:", "",
                  *_table(["Comparison", "Difference (95% interval)", "Clear?"], [_pair(p) for p in t["against_search"]])]
    recorded = [e for e in t["products"] if e.get("versions")]
    if recorded:
        lines += ["What ran:", "", *_table(
            ["System", "Version", "Its own LLM", "Runs", "Score of each run"],
            [[_full_name(e), ", ".join(f"{k} {v}" for k, v in e["versions"].items()), e.get("llm") or "–", len(e["runs"]),
              ", ".join(f"[{_pct(r['score'])}]({r['log']})" if r["log"] else _pct(r["score"]) for r in e["runs"])]
             for e in recorded])]
    effort = [e for e in t["products"] + t["methods"] if e.get("effort")]
    if effort:
        lines += [f"Speed (medians) and tokens. The tokens are what the product's own LLM read and wrote per {PER_SESSIONS:,} "
                  f"sessions of about {t['words_per_session']} words, thinking included:", "", *_table(
            ["System", "Memory shown (tokens)", "Share of conversation", "Search (s)", "Storing a story (s)", "Tokens read",
             "Tokens written", "Cost and tokens measured on"],
            [[_full_name(e), _num(e["effort"].get("context_tokens_median")),
              "–" if e["effort"].get("context_share_median") is None else f"{100 * e['effort']['context_share_median']:.0f}%",
              _num(e["effort"].get("search_s_median"), ".2f"), _num(e["effort"].get("ingest_s_median"), ".1f"),
              *(_millions((e.get("ai_use") or {}).get(k)) for k in ("tokens_read", "tokens_written")),
              f"{e['ai_use']['n_scenarios']} of {t['n_scenarios']} scenarios" if e.get("ai_use") else "–"] for e in effort])]
        lines += [f"{_full_name(e)} ran on {e['machine']} instead of GitHub's machines, so its times may differ for that "
                  "reason too.\n" for e in effort if e.get("machine")]
    return lines


def render(board: dict) -> str:
    lines = ["# ButterflyBench leaderboard", "", INTRO, "", f"Dataset v{board['dataset_version']}.", ""]
    if not any(t["ranked"] and t["products"] for t in board["tracks"]):
        lines += ["**No product is ranked yet.** A ranking needs complete runs on the `long` split of the current dataset.", ""]
    if board["ranking"]:
        size = {t["split"]: t["n_scenarios"] for t in board["tracks"]}
        lines += ["## Ranking", "", *_table(["Rank", "System", "ButterflyScore", "Scenarios"], [
            [r["rank"], r["name"], f"**{_pct(r['score'])}**", f"{size[r['split']]} (`{r['split']}`)"] for r in board["ranking"]])]
        if any(r["split"] == "tiebreak" for r in board["ranking"]):
            lines += ["Every product ran the `long` split. The ones that were too close to call there also ran the "
                      "[tiebreaker](docs/TIEBREAKER.md), which alone decides their order. Compare scores only within one split.", ""]
    for t in board["tracks"]:
        lines += _track(t)
    if board["retrieval"]:
        lines += [
            "## Retrieval only (no reader)", "",
            "Evidence recall: retrieved memory contains the current fact a question depends on. "
            "Stale contamination: retrieved memory contains an out-of-date fact (lower is better).", "",
        ]
        rows = []
        for t in board["retrieval"]:
            for e in t["entries"] + ([t["ceiling"]] if t["ceiling"] else []):
                blocked = e.get("cannot_run")
                rows.append([_full_name(e), e["type"], t["split"],
                             "can't run" if blocked else _pct(e["evidence_recall"]),
                             "can't run" if blocked else _pct(e["stale_contamination"]),
                             "–" if blocked else _num(e["effort"].get("context_tokens_median")), f"{e['n_probes']:,}"])
        lines += _table(["System", "Type", "Split", "Evidence recall", "Stale contamination", "Memory shown (tokens)",
                         "Questions"], rows)
    if board["not_compared"]:
        lines += ["## Runs that are not compared", "",
                  "These runs are kept for the record. Their numbers can't be set against the tables above.", "",
                  *_table(["System", "Split", "ButterflyScore", "Evidence recall", "Why it isn't compared", "Run"],
                          [[_full_name(e), e["split"], _score(e) if e.get("score") is not None else "–",
                            _pct(e.get("evidence_recall")), "; ".join(e["why"]), f"`{e['run_id']}`"]
                           for e in board["not_compared"]])]
    return "\n".join(lines).rstrip("\n") + "\n"


def board_json(board: dict) -> str:
    return json.dumps(board, indent=1, ensure_ascii=False) + "\n"
