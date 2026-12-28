# RippleBench

**Does your agent's memory notice what else changes when a fact changes?**

RippleBench tracks which AI memory tool currently handles changing facts best. It is an open benchmark for agent memory systems (Cognee, Mem0, Zep, Letta and others). It tests one thing that recall benchmarks miss: when a user says something that changes a fact, does the memory also update the facts that *depend* on it?

> Earlier: "I live in Boston. I'm on Eastern time, so 9am calls with my LA team are rough. My commute on the Red Line is 25 minutes."
>
> Later: "Big news, I moved to Seattle."
>
> Then: *"What time zone should I give for my standup?"* — the right answer is **Pacific**, not the **Eastern** the user stated outright. *"How long is my commute?"* — the right answer is **"I don't know anymore"**, not **25 minutes**.

The user never restates the time zone or the commute. A memory that stores facts as independent notes keeps serving the stale ones. RippleBench measures how often that happens.

## What it measures

Each scenario is a short life story told across dated chat sessions: background sessions that state a root fact plus facts that depend on it, unrelated filler sessions, then an update session that changes only the root fact. Questions come in four kinds:

| Kind | Example after a Boston → Seattle move | Right answer |
|---|---|---|
| **direct** (hop 0) | Which city do I live in now? | Seattle |
| **ripple** (hop 1–2) | What time zone am I in? · Should I set aside money for state income tax on my wages? | Pacific · not taxed (Washington has no wage tax) |
| **invalidated** (hop 1) | How long is my commute? | unknown (the old 25 minutes is stale) |
| **stable** | What's my sister's name? | unchanged |

Changes are phrased four ways: **explicit** ("I moved to Seattle"), **implicit** (mentioned in passing while asking for something else), **reversal** (a planned change that is called off) and **chain** (two changes in a row).

**RippleScore** combines five family scores with a harmonic mean: **direct** (the changed fact), **ripple** (facts whose new value follows from it), **invalidated** (facts it makes unknown), **stable** (facts it should leave alone) and **reversal** (dependent facts when a change is called off). Forced-choice questions are corrected for guessing, so a coin flip scores 0 on them. The harmonic mean is low whenever any family is low, so simple rules score 0: always answering "unknown", never updating, or updating only the fact you were told (see `ripplebench floors`). RippleBench also reports a 95% bootstrap interval, the **stale rate** (answers that repeat an out-of-date value), the **ripple gap** (direct minus ripple) and, with no LLM at all, **evidence recall** and **stale contamination** for retrieval. See [docs/DESIGN.md](docs/DESIGN.md).

## Dataset (v0.1)

| | |
|---|---|
| Scenarios | 372 (360 generated, 12 hand-written) |
| Questions | 2,913: 372 direct, 917 ripple (561 hop 1, 356 hop 2), 500 invalidated, 1,124 stable (183 of them reversal checks) |
| Domains | US moves, international moves, job changes, diet changes, transport changes, work-schedule changes |
| Splits | `mini` (24, one per domain × style), `dev` (54), `test` (306), `handwritten` (12), `long` (the 54 dev scenarios, each with 30-40 extra filler sessions; not part of `all`). On `long` the reader sees at most 1,500 tokens of memory, less than any of its conversations (about 2,400-3,300 tokens), so passing the whole conversation can't run there |

Scenarios are generated from hand-checked world-knowledge tables (time zones, which states tax wages, currencies, driving side, company headquarters) and pass a validator that checks, among other things, that no question leaks its answer, that the update never restates a dependent fact, and that filler never mentions one. See [data/README.md](data/README.md).

## Quick start

```bash
git clone https://github.com/James-Software/RippleBench && cd RippleBench
pip install -e ".[dev]"

ripplebench validate                                   # check the dataset
ripplebench list                                       # adapters and the env vars they need
ripplebench floors                                     # what trivial rules score (all 0)
ripplebench run --system bm25 --split mini --answer-mode context   # no keys needed
pytest -q
```

With a reader model (one fixed LLM answers for every system, so only retrieval differs):

```bash
export OPENAI_API_KEY=...                              # or ANTHROPIC_API_KEY with --reader anthropic:<model>
ripplebench run --system full-context --split mini --reader openai:gpt-6-luna
```

### Running Cognee

```bash
pip install -e ".[cognee]"
export LLM_API_KEY=...                                 # the key Cognee uses for its own LLM calls
ripplebench run --system cognee --split mini --reader openai:gpt-6-luna
# Cognee Cloud instead of the local library:
export COGNEE_API_KEY=... COGNEE_SERVICE_URL=https://<tenant>.aws.cognee.ai
ripplebench run --system cognee --opt mode=cloud --split mini
```

With an [OpenRouter](https://openrouter.ai) key, one key covers both Cognee's own LLM calls and the reader, and any model on OpenRouter can be swapped in. Embeddings stay on Cognee's local model (no key needed), so they're the same whichever LLM you test:

```bash
export OPENROUTER_API_KEY=sk-or-...
ripplebench run --system cognee --split mini \
  --opt llm=openrouter:<model slug> --reader openrouter:<model slug>
```

`--answer-mode native` scores Cognee's own graph-completion answer instead of the shared reader's. Runs resume: pass the same `--run-id` to continue one that stopped.

### Running in the cloud with GitHub Actions

You don't need to run anything on your own computer. Add your keys as repository secrets (**Settings → Secrets and variables → Actions**), then start the **Benchmark** workflow from the Actions tab and pick a system and split. Results are uploaded as a workflow artifact.

| Secret | Used by |
|---|---|
| `OPENROUTER_API_KEY` (or an OpenRouter key saved as `LLM_API_KEY`) | the memory system's own LLM (the workflow's `llm` input, e.g. `openrouter:<model slug>`) and the `openrouter:<model slug>` reader |
| `LLM_API_KEY` | Cognee (local mode) and, if no `OPENAI_API_KEY` is set, the OpenAI reader |
| `OPENAI_API_KEY` | OpenAI reader |
| `ANTHROPIC_API_KEY` | Anthropic reader |
| `COGNEE_API_KEY`, `COGNEE_SERVICE_URL` | Cognee Cloud |
| `MEM0_API_KEY` | Mem0 |
| `ZEP_API_KEY` | Zep |
| `LETTA_API_KEY` | Letta |

Never commit a key to the repo; `.env` files are git-ignored.

## Systems

| Adapter | What it is | Needs |
|---|---|---|
| `null` | retrieves nothing (what the reader guesses) | — |
| `recency` | last 8 turns | — |
| `bm25` | lexical search over turns | — |
| `full-context` | the whole conversation | — |
| `cognee` | [Cognee](https://github.com/topoteretes/cognee) `remember` / `recall`, local or cloud | `LLM_API_KEY` or `COGNEE_API_KEY` |
| `mem0` | Mem0 hosted platform | `MEM0_API_KEY` |
| `zep` | Zep Cloud v4 knowledge graph (skips invalidated edges) | `ZEP_API_KEY` |
| `letta` | one Letta agent per scenario | `LETTA_API_KEY` |

Adapter details, options and how to add your own: [docs/ADAPTERS.md](docs/ADAPTERS.md). Product adapters are checked against the real SDK signatures and unit-tested with fakes; results are on the [leaderboard](LEADERBOARD.md).

## Results

Mini split (24 scenarios, 188 questions). Every system runs self-hosted with DeepSeek V4.1 Flash through OpenRouter for its own LLM calls, the same local embedding model, and the same reader. Mini is small, so the 95% intervals are wide; LangMem's interval reaches 0 because its reversal score varies a lot across scenarios.

| System | RippleScore (95% CI) | Direct | Ripple hop 1 | Ripple hop 2 | Invalidated | Stable | Reversal |
|---|---|---|---|---|---|---|---|
| Full conversation (ceiling) | 88.0 (81.2–93.8) | 100 | 77 | 86 | 75 | 97 | 92 |
| MemoryOS | 87.8 (83.2–91.8) | 100 | 91 | 80 | 72 | 92 | 96 |
| LangMem | 81.5 (0.0–95.2) | 92 | 91 | 80 | 97 | 89 | 58 |
| Cognee | 76.2 (65.3–85.4) | 100 | 77 | 59 | 50 | 95 | 96 |
| Letta | 70.3 (42.7–84.4) | 92 | 45 | 43 | 59 | 97 | 96 |
| Mem0 | 69.8 (53.3–80.0) | 100 | 59 | 27 | 63 | 95 | 83 |
| Graphiti | 0.0 (0.0–27.9) | 58 | 18 | 0 | 50 | 72 | 23 |
| Keyword search (BM25) | 0.0 | 29 | 0 | 0 | 22 | 78 | 67 |

On the long split the reader sees at most 1,500 tokens of memory, so passing the whole conversation can't run there.

Retrieval only, no LLM involved. "Current" is evidence recall (the retrieved memory contains the fact the answer depends on); "stale" is stale contamination (it also contains an out-of-date fact; lower is better).

| System | All 372 scenarios: current / stale | Long split (54): current / stale |
|---|---|---|
| Full conversation | 100.0% / 94.7% | can't run |
| Cognee, vector chunks only (top 8) | 99.9% / 94.7% | 94.8% / 92.4% |
| Keyword search (top 8) | 53.7% / 74.0% | 43.7% / 68.1% |
| Recent turns (last 8) | 42.3% / 2.6% | 0.0% / 0.0% |

Full results: [LEADERBOARD.md](LEADERBOARD.md).

## How RippleBench relates to other work

RippleBench complements recall benchmarks such as **LoCoMo** (Maharana et al., 2024, arXiv:2402.17753) and **LongMemEval** (Wu et al., 2025, arXiv:2410.10813, whose `knowledge-update` questions cover single facts). Several 2026 benchmarks study memory updates:

- **StaleBench** (Murshed, arXiv:2611.19752) — 892 changing Wikidata facts, one fact at a time, testing Mem0, Graphiti and LangMem.
- **Supersede** (Patel, arXiv:2606.27472) — LongMemEval's knowledge-update questions as an RL training environment for LLMs that manage their own memory.
- **MEME** (Jung et al., arXiv:2605.12477) — six tasks including *Cascade*, where a dependent fact changes by an if-then rule stated in the conversation.
- **StateChangeBench** (Wang et al., arXiv:2611.02912) — 50 hand-built cases at cascade depths 0–3.
- **DUNE** (Ma et al., arXiv:2612.03740) — keeping a system's own derived memories consistent when sources change.

Not to be confused with **RippleEdits** (Cohen et al., arXiv:2307.12976), which tests ripple effects of editing a model's *weights*. RippleBench tests external memory systems.

What RippleBench adds: ripples that follow from **common world knowledge rather than a rule stated in the chat**; dependent facts the user **stated outright before the change**, so stale values are really in memory; **stable facts scored alongside** ripples, so a system can't win by forgetting everything; personal, conversational facts; four update styles; and an **adapter harness that runs real memory products head to head** with one fixed reader. Cognee and Letta are not evaluated in any of the papers above.

## Repository layout

```
data/ripplebench-v0.1/     the dataset (JSONL)
src/ripplebench/           schema, generator, validator, adapters, runner, scoring, CLI
tests/                     pytest suite (no network, no keys)
docs/DESIGN.md             design and scoring
docs/ADAPTERS.md           adapters and writing your own
LEADERBOARD.md             results
```

## Author

James T ([James-Software](https://github.com/James-Software)).

## License

Code: MIT. Data: CC BY 4.0. Company names in the job-change scenarios are real because the ripples depend on public facts about them (for example, where a company is headquartered); all people and conversations are fictional.
