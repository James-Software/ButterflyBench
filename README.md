# ButterflyBench

[Leaderboard](https://butterflybenchmark.com/) · [Dataset](https://butterflybenchmark.com/dataset) · [Scoring](https://butterflybenchmark.com/scoring)

**Does your agent's memory notice what else changes when a fact changes?**

ButterflyBench tracks which AI memory tool currently handles changing facts best. It is an open benchmark for agent memory systems (Cognee, Mem0, Zep, Letta and others). It tests one thing that recall benchmarks miss: when a user says something that changes a fact, does the memory also update the facts that *depend* on it?

> Earlier: "I live in Boston. I'm on Eastern time, so 9am calls with my LA team are rough. My commute on the Red Line is 25 minutes."
>
> Later: "Big news, I moved to Seattle."
>
> Then: *"What time zone should I give for my standup?"* — the right answer is **Pacific**, not the **Eastern** the user stated outright. *"How long is my commute?"* — the right answer is **"I don't know anymore"**, not **25 minutes**.

The user never restates the time zone or the commute. A memory that stores facts as independent notes keeps serving the stale ones. ButterflyBench measures how often that happens. The name comes from the butterfly effect: one small change, and everything that follows from it.

## What it measures

Each scenario is a short life story told across dated chat sessions: background sessions that state a root fact plus facts that depend on it, unrelated filler sessions, then an update session that changes only the root fact. Questions come in four kinds:

| Kind | Example after a Boston → Seattle move | Right answer |
|---|---|---|
| **direct** (hop 0) | Which city do I live in now? | Seattle |
| **ripple** (hop 1–2) | What time zone am I in? · Should I set aside money for state income tax on my wages? | Pacific · not taxed (Washington has no wage tax) |
| **invalidated** (hop 1) | How long is my commute? | unknown (the old 25 minutes is stale) |
| **stable** | What's my sister's name? | unchanged |

Changes are phrased four ways: **explicit** ("I moved to Seattle"), **implicit** (mentioned in passing while asking for something else), **reversal** (a planned change that is called off) and **chain** (two changes in a row).

**ButterflyScore** is the mean of five family scores: **direct** (the changed fact), **ripple** (facts whose new value follows from it), **invalidated** (facts it makes unknown), **stable** (facts it should leave alone) and **reversal** (dependent facts when a change is called off). Forced-choice questions are corrected for guessing, so a coin flip scores 0 on them. Fixed rules mark the scale: always answering "unknown" scores 20, recalling everything perfectly while working out nothing scores 60, and calling every dependent fact unknown scores about 70 (see `butterflybench floors`). ButterflyBench also reports a 95% bootstrap interval, the **stale rate** (answers that repeat an out-of-date value), the **ripple gap** (direct minus ripple), cost and speed, and, with no LLM at all, **evidence recall** and **stale contamination** for retrieval. See [docs/DESIGN.md](docs/DESIGN.md).

**Ranking.** Every product runs the `long` split, where each conversation is more than twice the 1,000 tokens of memory a system may show the reader. A rank is 1 plus the number of products that score clearly higher in a paired comparison, so products the data can't tell apart share a rank. The three that shared first place ran a [tiebreaker](docs/TIEBREAKER.md) on 360 new stories, which alone decides their order: Cognee is first, and Letta and Mem0 are still tied for second.

## Dataset (v0.3)

| | |
|---|---|
| Scenarios | 372 (360 generated, 12 LLM-generated) |
| Questions | 2,899: 372 direct, 912 ripple (554 hop 1, 358 hop 2), 490 invalidated, 1,125 stable (182 of them reversal checks) |
| Domains | US moves, international moves, job changes, diet changes, transport changes, work-schedule changes |
| Splits | `mini` (24, one per domain × style), `dev` (54), `test` (306), `handwritten` (12), `long` (72 of the test scenarios, each with 30-40 extra filler sessions and three about other people going through the same kind of change; 559 questions; not part of `all`), `tiebreak` (360 newer stories made like `long`, for products that tied there; 2,806 questions; not part of `all` or the counts above). `long` conversations run about 2,800-3,700 tokens. Tune on `mini` and `dev`; no `long` scenario comes from them |

Scenarios are generated from world-knowledge tables (time zones, which states tax wages, currencies, driving side, company headquarters), most of them checked against the IANA time zone database or Wikidata, and pass a validator that checks, among other things, that no question leaks its answer, that the update never restates a dependent fact, that neither filler nor news about other people mentions one, and that no filler topic is a second answer to a question. See [data/README.md](data/README.md).

## Quick start

```bash
git clone https://github.com/James-Software/ButterflyBench && cd ButterflyBench
pip install -e ".[dev]"

butterflybench validate                                   # check the dataset
butterflybench list                                       # adapters and the env vars they need
butterflybench floors                                     # what fixed answering rules score
butterflybench run --system bm25 --split mini --answer-mode context   # no keys needed
pytest -q
```

With a reader model (one fixed LLM answers for every system, so only retrieval differs):

```bash
export OPENAI_API_KEY=...                              # or ANTHROPIC_API_KEY with --reader anthropic:<model>
butterflybench run --system full-context --split mini --reader openai:gpt-6-luna
```

### Running Cognee

```bash
pip install -e ".[cognee]"
export LLM_API_KEY=...                                 # the key Cognee uses for its own LLM calls
butterflybench run --system cognee --split mini --reader openai:gpt-6-luna
# Cognee Cloud instead of the local library:
export COGNEE_API_KEY=... COGNEE_SERVICE_URL=https://<tenant>.aws.cognee.ai
butterflybench run --system cognee --opt mode=cloud --split mini
```

With an [OpenRouter](https://openrouter.ai) key, one key covers both Cognee's own LLM calls and the reader, and any model on OpenRouter can be swapped in. Embeddings stay on Cognee's local model (no key needed), so they're the same whichever LLM you test:

```bash
export OPENROUTER_API_KEY=sk-or-...
butterflybench run --system cognee --split mini \
  --opt llm=openrouter:<model slug> --reader openrouter:<model slug>
```

### Publishing a result

```bash
butterflybench run --system cognee --split long \
  --opt llm=openrouter:deepseek/deepseek-v4.1-flash-1214 --reader openrouter:deepseek/deepseek-v4.1-flash-1214
butterflybench publish results/<run_id>                   # summary, packages and every answer -> leaderboard/runs/
butterflybench leaderboard --out LEADERBOARD.md --json leaderboard/board.json
```

The website is built from `leaderboard/board.json`, and its dataset page from the files in `data/`. A run that is incomplete, uses another dataset version or memory budget, has more than 1% blank answers, doesn't record the product's version, or ran the product on another LLM or host than the ones above is listed with the reason instead of being compared. A run that was carried on in several workflow runs is published with `--parts <folder> <folder>`, the shards of each as `gh run download` saves them, so that its cost leaves out stories that were dropped partway. Publishing more runs of the same setup averages them, and the interval then covers how much the product varies from run to run. `butterflybench compare <run> <run>` prints the paired difference between two runs, and `butterflybench reanswer <run> --reader <other model> --out <new run>` checks that a result holds for another reader without running the memory system again.

`--answer-mode native` scores Cognee's own graph-completion answer instead of the shared reader's. Runs resume: pass the same `--run-id` to continue one that stopped, as long as the product, models, data and code are the same. `--max-cost 5` stops once $5 was spent on LLM calls. A run that stops early, because the limit, the credits or `--max-minutes` ran out, keeps its finished stories.

With an OpenRouter key, every LLM call goes through a local relay (`src/butterflybench/relay.py`). It sends the benchmark's model to one host (`ornn/fp8`, or `pareto-inference/fp8` for the tiebreaker; `--llm-host any` turns that off), counts tokens and cost for every product, and tries calls again that failed for a passing reason. If a call still never comes through, the story is run again, because a product may store nothing and carry on.

Every run saves what it was under `provenance` in `summary.json`: the product's version, its LLM and the models and hosts that answered, the embedding model, the reader's settings and prompt hash, the hash of the story files, and the commit of this repo. `environment.json` lists every installed package.

### Running in the cloud with GitHub Actions

You don't need to run anything on your own computer. Add your keys as repository secrets (**Settings → Secrets and variables → Actions**), then start the **Benchmark** workflow from the Actions tab and pick a system and split. It can split the stories over parallel jobs, repeat the whole run, have a second reader answer from the same retrieved memory, and stop at a spending limit. Results are uploaded as a workflow artifact.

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

### Running it on boat.dev

The **Benchmark** workflow's `machine` input picks where the run happens: `ubuntu-latest` is GitHub's machines (the default), `boat` is [boat.dev](https://boat.dev)'s. GitHub limits how many jobs an account runs at once, and jobs on Boat don't count towards that. Results are uploaded to GitHub the same way.

1. Install the [Boat command line tool](https://docs.boat.dev) and sign in. Running GitHub jobs needs a paid plan.
2. Run `boat ci connect`. It opens GitHub, where you install the Boat CI app and choose which repositories it can see.
3. For a public repository, run `boat ci public <your GitHub name> on --users <your GitHub name>`, so that only runs you start use your Boat credit.
4. Start the **Benchmark** workflow with `machine` set to `boat`.

The jobs read the same repository secrets, so your model key is used on Boat's machines. Boat bills machine time by the minute to the account that connected the app; `max_cost` limits only what the models cost. A machine there has 4 cores and 8 GB of memory. The score doesn't use timings, but search and storing times do depend on the machine, so run all of one product's stories on the same kind.

## Systems

| Adapter | What it is | Needs |
|---|---|---|
| `null` | retrieves nothing (what the reader guesses) | — |
| `recency` | the most recent turns, up to the memory budget | — |
| `bm25` | lexical search over turns, up to the memory budget | — |
| `vector` | the sessions closest in meaning, word for word, up to the memory budget | — |
| `full-context` | the whole conversation | — |
| `cognee` | [Cognee](https://github.com/topoteretes/cognee) `remember` / `recall`, local or cloud | `OPENROUTER_API_KEY`, `LLM_API_KEY` or `COGNEE_API_KEY` |
| `mem0-oss` | [Mem0](https://mem0.ai)'s open-source library | `OPENROUTER_API_KEY` |
| `graphiti` | [Graphiti](https://github.com/getzep/graphiti), the open-source engine behind Zep | `OPENROUTER_API_KEY` |
| `letta-selfhosted` | a self-hosted [Letta](https://www.letta.com) V1 server, which Letta has retired, one agent per scenario | `OPENROUTER_API_KEY`, PostgreSQL |
| `langmem` | [LangMem](https://langchain-ai.github.io/langmem/)'s memory manager | `OPENROUTER_API_KEY` |
| `a-mem` | [A-MEM](https://github.com/WujiangXu/A-mem-sys) | `OPENROUTER_API_KEY` |
| `memoryos` | [MemoryOS](https://baijia.online/memoryos/) | `OPENROUTER_API_KEY` |
| `mem0` | [Mem0](https://mem0.ai) hosted platform | `MEM0_API_KEY` |
| `zep` | [Zep](https://www.getzep.com) Cloud v4 knowledge graph (skips invalidated edges) | `ZEP_API_KEY` |
| `letta` | [Letta](https://www.letta.com) Cloud, one agent per scenario | `LETTA_API_KEY` |

Adapter details, options and how to add your own: [docs/ADAPTERS.md](docs/ADAPTERS.md). Product adapters are checked against the real SDK signatures and unit-tested with fakes; results are on the [leaderboard](LEADERBOARD.md).

## Results

[LEADERBOARD.md](LEADERBOARD.md) has the ranking, AI cost, paired differences, speed and tokens, retrieval numbers, and every run that isn't compared with the reason. Each published run keeps its answers in `leaderboard/runs/<run_id>/answers.jsonl`, so scores can be recomputed with `butterflybench rescore`.

**Disclosure:** the author is an incoming Cognee ambassador. Cognee is run and scored by the same rules as every other product, and all the code, data and results are in this repository.

## How ButterflyBench relates to other work

ButterflyBench complements recall benchmarks such as **LoCoMo** (Maharana et al., 2024, arXiv:2402.17753) and **LongMemEval** (Wu et al., 2025, arXiv:2410.10813, whose `knowledge-update` questions cover single facts). Several 2026 benchmarks study memory updates:

- **StaleBench** (Murshed, arXiv:2611.19752) — 892 changing Wikidata facts, one fact at a time, testing Mem0, Graphiti and LangMem.
- **Supersede** (Patel, arXiv:2606.27472) — LongMemEval's knowledge-update questions as an RL training environment for LLMs that manage their own memory.
- **MEME** (Jung et al., arXiv:2605.12477) — six tasks including *Cascade*, where a dependent fact changes by an if-then rule stated in the conversation.
- **StateChangeBench** (Wang et al., arXiv:2611.02912) — 50 hand-built cases at cascade depths 0–3.
- **DUNE** (Ma et al., arXiv:2612.03740) — keeping a system's own derived memories consistent when sources change.

**RippleEdits** (Cohen et al., arXiv:2307.12976) tests ripple effects of editing a model's *weights*. ButterflyBench tests external memory systems.

What ButterflyBench adds: ripples that follow from **common world knowledge rather than a rule stated in the chat**; dependent facts the user **stated outright before the change**, so stale values are really in memory; **stable facts scored alongside** ripples, so a system can't win by forgetting everything; personal, conversational facts; four update styles; and an **adapter harness that runs real memory products head to head** with one fixed reader. Cognee and Letta are not evaluated in any of the papers above.

## Repository layout

```
data/butterflybench-v0.3/     the dataset (JSONL)
scripts/                   LLM-generated stories, fact check against Wikidata
src/butterflybench/           schema, generator, validator, adapters, runner, scoring, CLI
tests/                     pytest suite (no network, no keys)
docs/DESIGN.md             design and scoring
docs/ADAPTERS.md           adapters and writing your own
leaderboard/               published runs, and board.json for the website
LEADERBOARD.md             results, built from leaderboard/runs
site/                      the website
CONTRIBUTING.md            how results get ranked, adapter rules, disclosure
CITATION.cff               how to cite
```

## Author

James T ([James-Software](https://github.com/James-Software)).

## License

All web crawlers are welcome. You may scrape and index ButterflyBench and use it for AI retrieval, reasoning and LLM training under the licenses below. If you train on evaluation stories, disclose that overlap when reporting scores.

Code: MIT. Data: CC BY 4.0. Company names in the job-change scenarios are real because the ripples depend on public facts about them (for example, where a company is headquartered); all people and conversations are fictional.
