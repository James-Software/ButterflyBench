# Adapters

An adapter connects one memory system to RippleBench. The runner drives every
adapter the same way, once per scenario:

```
setup()                      once per run
start_scenario(scenario)     fresh, isolated namespace
ingest_session(session)      each session, in date order
finish_ingest()              wait for background processing
retrieve(question)           once per probe -> RetrievalResult
end_scenario()               delete what was stored
teardown()                   once per run
```

`retrieve` returns *retrieved memory* (`context`, plus `items` when the system
returns discrete memories), so one fixed reader model answers for every system.
Products that answer questions themselves may also fill `native_answer`, which
the runner scores with `--answer-mode native`.

Each scenario's namespace is `"{run_id}_{scenario.id}"`, lower case with `-`
replaced by `_` (`MemoryAdapter.namespace`). Pass a distinct `run_id` option
per run so two runs never share stored memories.

Adapters are looked up by name in `ripplebench.adapters.ADAPTERS` and imported
lazily, so a missing SDK only matters for the adapter you use:

```python
from ripplebench.adapters import get_adapter
adapter = get_adapter("zep", run_id="2026-12-28a", top_k=10)
adapter.setup()   # raises AdapterUnavailable if the SDK or a key is missing
```

Self-hosted systems run their open-source engine on the benchmark machine.
They all use the same LLM, through OpenRouter (`OPENROUTER_API_KEY`, model from
`llm="openrouter:<slug>"` or `RIPPLEBENCH_LLM`), and the same local embedding
model (`perplexity-ai/pplx-embed-v1-0.6b` via fastembed), so scores differ only
by memory design.

| name | system | runs | install extra | needs |
|---|---|---|---|---|
| `cognee` | Cognee | self-hosted | `cognee` | `OPENROUTER_API_KEY` (graph pipeline); none for `pipeline=chunks` |
| `mem0-oss` | Mem0 | self-hosted | `mem0-oss` | `OPENROUTER_API_KEY`, spaCy `en_core_web_sm` |
| `graphiti` | Graphiti | self-hosted | `graphiti` (Python 3.11+) | `OPENROUTER_API_KEY` |
| `letta-selfhosted` | Letta V1 server (retired by Letta; its successor, Letta Code, has no adapter yet) | self-hosted | `letta`, `local-embeddings` | `OPENROUTER_API_KEY`, Letta server 0.16.8, Postgres with pgvector |
| `langmem` | LangMem | self-hosted | `langmem` | `OPENROUTER_API_KEY` |
| `a-mem` | A-MEM | self-hosted | `a-mem` | `OPENROUTER_API_KEY` |
| `memoryos` | MemoryOS | self-hosted | `memoryos` | `OPENROUTER_API_KEY`, git checkout in `MEMORYOS_SRC` |
| `mem0` | Mem0 Platform | hosted | `mem0` | `MEM0_API_KEY` |
| `zep` | Zep Cloud | hosted | `zep` | `ZEP_API_KEY` |
| `letta` | Letta Cloud | hosted | `letta` | `LETTA_API_KEY` |
| `backboard` | Backboard | hosted | `backboard` | `BACKBOARD_API_KEY` |
| `cognee` with `mode=cloud` | Cognee Cloud | hosted | `cognee` | `COGNEE_API_KEY`, `COGNEE_SERVICE_URL` |

Plain methods (`null`, `full-context`, `recency`, `bm25`) need nothing.
`.github/workflows/benchmark.yml` installs each system's dependencies.

Not included: Memori (`memori` 3.x) stores data in a local SQL database, but
its memory extraction always runs on Memori Labs' hosted API, so the LLM
cannot be held constant with the self-hosted systems.

Never put keys in files in this repository. Export them in your shell, or keep
them in an untracked `.env` that you source.

---

## Cognee (`cognee`)

Cognee turns text into a knowledge graph and answers from it.

**Modes**

- `mode="local"` (default): the library runs in-process. Its SQLite, LanceDB
  and Kuzu stores go in a new temporary directory per run (`root_dir` to pick
  one, `keep_data=True` to keep it), set through
  `cognee.config.data_root_directory` / `system_root_directory`. Needs
  `LLM_API_KEY`. The adapter sets `TELEMETRY_DISABLED=1` and `ENABLE_BACKEND_ACCESS_CONTROL=false` before
  importing cognee (unless you set it), so one default user owns everything.
- `mode="cloud"`: calls go to a Cognee Cloud or self-hosted instance via
  `await cognee.serve(url=COGNEE_SERVICE_URL, api_key=COGNEE_API_KEY)`.
  `serve()` saves the key to `~/.cognee/cloud_credentials.json`; the adapter
  puts that file back the way it found it right after connecting (pass
  `persist_credentials=True` to keep Cognee's behaviour), and calls
  `cognee.disconnect()` in teardown.

**Ingest.** `ingest="session"` (default) sends one text per session,
`ingest="turn"` one per turn. Every line is prefixed with the session date,
`[2026-03-14] user: ...`, so the graph can order facts in time. With
`api="v2"` (default) each text goes through `cognee.remember(text,
dataset_name=ns)` (add + cognify + improve). With `api="v1"` each text goes
through `cognee.add`, and `finish_ingest` runs one `cognee.cognify(datasets=[ns])`.

No `session_id` is ever passed. Cognee's session cache would answer from the
raw conversation and bypass the graph, which is not what we want to measure.

**Retrieval.** For completion query types (default `"HYBRID_COMPLETION"`,
Cognee's own default search type, `top_k` 15) the adapter calls
`cognee.search(question, query_type=..., datasets=[ns], top_k=...,
only_context=True, verbose=True)` and gives the reader Cognee's retrieved
context (`context_result`), the way Cognee's agent-memory runtime feeds an
external agent. With `native=True` the same call also returns Cognee's own
answer as `native_answer`. Other query types (such as `"CHUNKS"`) use
`cognee.recall(..., auto_route=False)`. The query type is pinned so results
are reproducible. Memory-state markers (results with `source == "system"`) go
to `meta["markers"]`, not the context. After import, `setup()` restores any
LLM or embedding variable that a project `.env` overrode.

**Keyless chunks pipeline.** `pipeline="chunks"` (local mode
only) adds the text with `cognee.add`, then in `finish_ingest` runs only
Cognee's indexing tasks (`get_indexing_tasks()`: classify, chunk, embed; no LLM
call) through `cognee.run_custom_pipeline(..., skip_connection_test=True)`,
and searches `CHUNKS`. It needs no `LLM_API_KEY`: embeddings fall back to the
local fastembed model `perplexity-ai/pplx-embed-v1-0.6b`, a ~710 MB download
from Hugging Face on first use, and even `cognee.add` loads that model. It runs
on GitHub Actions runners at about 20–35 seconds per scenario.
This measures Cognee's vector layer only, not its knowledge graph, so its
results are labeled `cognee (pipeline=chunks, ...)` on the leaderboard and
should not be read as Cognee's full score.

**Cleanup.** `end_scenario` calls `cognee.forget(dataset=ns)` (`reset="dataset"`,
default). `reset="all"` (local only) calls `cognee.prune.prune_data()` and
`cognee.prune.prune_system(metadata=True)`; `reset="none"` keeps everything.

**Options:** `mode`, `api`, `pipeline`, `query_type`, `native`, `ingest`, `top_k` (15),
`reset`, `root_dir`, `keep_data`, `persist_credentials`, `run_id`.

## Mem0 (`mem0`)

**Modes.** `mode="hosted"` (default) uses `mem0.MemoryClient` with
`MEM0_API_KEY` (`host` option to override the API host). `mode="oss"` uses
`mem0.Memory()` in-process with its default config, which needs
`OPENAI_API_KEY`. `MEM0_TELEMETRY` is set to `False` unless you set it.

**Isolation.** Each scenario is its own Mem0 `user_id` (the namespace). Writes
pass `user_id=ns`; reads pass `filters={"user_id": ns}`, because the v3
`search` and `get_all` endpoints reject a top-level `user_id`.

**Ingest.** One `add` per session: the turns as `{"role", "content"}` messages,
`timestamp` = the session date at noon UTC (Unix seconds; turn off with
`use_timestamps=False`), and `metadata={"session_id", "session_date"}`.
Hosted `add` is processed in the background, so `finish_ingest` polls
`get_all(filters={"user_id": ns})` until the count is unchanged for
`settle_polls` (2) polls `poll_interval` (3 s) apart, or `settle_seconds` (60)
pass. A scenario whose memories are still processing at the timeout is scored
on what exists, so raise `settle_seconds` if counts look low.

**Retrieval.** `search(question, filters={"user_id": ns}, top_k=top_k)`
(default 10 hosted, 20 for `mem0-oss`, the library's default). `mem0-oss` also
passes `threshold=0`: by default Mem0 drops memories with a vector similarity
below 0.1, which with the shared embedding model includes ones that belong to
the question. It checks at setup that Mem0's BM25 model and spaCy entity model
load, since Mem0 otherwise falls back silently to plain vector search
(`require_hybrid_search=false` skips the check). Each memory is rendered as
`- text (created YYYY-MM-DD, updated YYYY-MM-DD)`, which tells the reader which
memories were revised.

**Cleanup.** `delete_all(user_id=ns)`.

**Options:** `mode`, `top_k`, `threshold` (oss), `settle_seconds`,
`poll_interval`, `settle_polls`, `use_timestamps`, `host`, `run_id`. No native answer.

## Graphiti (`graphiti`)

Zep's open-source temporal knowledge graph, run in-process. Each session is one
episode dated with the session date; Graphiti's LLM extracts facts as edges and
closes the ones a later episode contradicts.

**Retrieval.** `graphiti.search(question, group_ids=[ns], scope=["edges",
"nodes"], limit=top_k, sim_min_score=sim_min_score)`, `top_k` 10 facts and 10
entities, the two parts of Graphiti's own context string. An edge links two
entities; what concerns only one ("I'm vegan now") can only be in that entity's
summary, which a search of the edges alone never returns. Edges come first, rendered as
`- fact (valid from YYYY-MM-DD)`, with closed ones kept and marked `[no longer
true]`, then `- name: summary` for each entity.

**Similarity cutoff.** Graphiti drops vector matches below a cosine similarity of
0.6 by default. The right value depends on the embedding model: with the shared
local one, 0.6 leaves most questions with fewer than five of the ten edges asked
for. The adapter passes `sim_min_score=0`, which returns the `top_k` best matches
like the other adapters. Graphiti also
searches with 0.6 while it stores an episode, to find edges a new fact might
contradict; that call has no option for it and keeps the default.

**Options:** `top_k`, `scope`, `sim_min_score`, `include_invalid`, `run_id`. No native
answer.

## Zep (`zep`)

Zep keeps a temporal knowledge graph per user. Facts are edges with `valid_at`
and `invalid_at`, and Zep closes a fact when a later message contradicts it,
which is exactly the behaviour RippleBench probes.

**Isolation.** One Zep user per scenario: `user.create(user_id=ns,
first_name=persona)`. One thread per session (`thread.create(user_uuid=...)`),
or one per scenario with `thread_per_session=False`. `end_scenario` calls
`user.delete(user_uuid)`, which removes the user's threads and graph.

**Ingest.** Each turn becomes an `AddMessage(role, name, content,
reference_time)`. `name` is the persona for user turns and `"assistant"`
otherwise; `reference_time` is the session date (`2026-03-14T12:00:00Z`), so
validity dates follow the story rather than the time of the run. Messages go
in batches of `batch_size` (30). Each `thread.add_messages` returns a task;
`finish_ingest` polls `task.get(task_uuid)` until each one is `succeeded`,
`partial` or `failed`, or `task_timeout` (300 s) passes. Unfinished and failed
task ids are kept in `adapter.last_ingest`.

**Retrieval.**

- `context_mode="edges"` (default): `graph.search_edges(graph_uuid,
  query=question, page_size=top_k)` (the user's graph; `top_k` default 10,
  optional `reranker`). Each edge is rendered as `- fact (valid from
  YYYY-MM-DD)`. Edges with `invalid_at` or `expired_at` set are kept by
  default as `- fact (valid A to B) [no longer true]`, so the reader can see
  what Zep marked as changed (this matters for reversals, where a cancelled
  plan's edges are the ones invalidated). `include_invalid=False` skips them.
- `context_mode="thread"`: `thread.get_context(latest_thread_uuid).context`,
  Zep's own context block for the most recent thread.

**Options:** `context_mode`, `include_invalid`, `top_k`, `thread_per_session`,
`batch_size`, `task_timeout`, `poll_interval`, `reranker`, `run_id`. No native
answer.

## Backboard (`backboard`)

Backboard is a hosted API for many LLMs with its own long-term memory. A message
sent with memory on makes Backboard extract facts from it and add, update or
delete what it holds. Which model extracts them is Backboard's choice and isn't
documented, so the memory LLM can't be held constant as it is for the
self-hosted systems.

**Isolation.** Memories belong to an assistant and are shared by its threads, so
each scenario gets its own assistant. `end_scenario` resets its memories and
deletes it, which deletes its threads.

**Ingest.** Each session is a thread and each user turn one message, with the
session date in front (`[2026-03-14] ...`). Backboard's assistant writes its own
replies, so the scripted ones are not sent; `include_assistant=true` puts a
scripted reply in front of the user turn that follows it. The adapter waits for
each `memory_operation_id` to be `COMPLETED` before it sends the next message.

**Retrieval.** Each question is a message in a new thread in `Readonly` mode,
which saves nothing. Its `retrieved_memories` are the context. Memory Pro's
retrieval can't be reached another way: `/memories/search` is a plain semantic
search.

**Spending limit.** With a reader, `--max-cost` counts the reader's calls and
not what Backboard charges. Set `BACKBOARD_MIN_BALANCE` (in GitHub Actions, a
repository variable) to the dollars the account has to keep: below it no story
starts, in any job, and the run can be carried on later.

**Options:** `memory` (`pro` or `lite`), `llm` (writes the replies, default the
benchmark's model on the benchmark's host), `include_assistant`,
`track_balance` (cost as the drop in the account's balance; needs an account
nothing else uses meanwhile), `operation_timeout`,
`poll_interval`, `request_timeout`. The native answer is the assistant's own
reply to the question.

## Letta (`letta`)

Letta runs a stateful agent that manages its own memory: an in-context "human"
block plus an archival store it writes to with tools.

**Connection.** `Letta(api_key=LETTA_API_KEY)` for Letta Cloud. With
`LETTA_BASE_URL` set (a self-hosted server), the key is optional.

**Isolation.** One agent per scenario, `agents.create(name=ns, model=...,
embedding=..., memory_blocks=[human (empty), persona], tags=["ripplebench"])`,
deleted with `agents.delete(agent_id)` in `end_scenario`. The model comes from
the `model` option, else `RIPPLEBENCH_LETTA_MODEL`, else
`openai/gpt-4.1-mini`; the embedding from `embedding`
(`openai/text-embedding-3-small`).

**Ingest** (`ingest="messages"`). Each user turn is sent as a message,
`[YYYY-MM-DD] text`, and the agent decides what to store. The scenario's
assistant turns are not sent (the agent writes its own replies) unless
`include_assistant=True`. Every turn is an agent step with LLM calls, so Letta
ingest is the slowest and most expensive of the four.

**Retrieval.** Hosted mode: the current "human" block plus the top archival
passages (`agents.passages.search`, `top_k=5`). Self-hosted mode follows what
a default `letta_v1_agent` sees: every core memory block, plus the newest
in-context user and assistant messages (`recall`, default on) up to the
4,000-character budget. A default agent has only `conversation_search`,
`memory_insert` and `memory_replace`, so archival passages are added only
with `archival_tools=true`.

**Options:** `model`, `embedding`, `top_k`, `native`, `include_assistant`,
`persona`, `run_id`.

---

## LangMem (`langmem`)

LangChain's open-source long-term memory library (langmem 0.0.30), run
in-process. After each session its memory store manager looks up related
memories in a LangGraph `InMemoryStore` and has the LLM insert or patch
free-text memories (`enable_deletes=true` also lets it remove them; LangMem's
default is off). Turns carry their session date. Retrieval is a semantic
search over the scenario's namespace, top 10 by default, one memory per line.
LangMem puts no limit on the length of a memory; one longer than 4,096 tokens is
stored whole and embedded by its first 4,096.

## A-MEM (`a-mem`)

A-MEM stores each turn as a Zettelkasten-style note: the LLM writes its
keywords, context and tags, then decides whether to link it to its nearest
notes and rewrite their context and tags ("memory evolution"). The adapter
runs A-mem-sys (pinned commit `f303dfc`) in-process with an on-disk Chroma
store per scenario, `top_k` 10 (the paper's `retrieve_k`). Empty or
unparseable model replies, which A-MEM drops silently, count as errors. The
PyPI package named `agentic-memory` is a different
project, so the extra installs from git. Retrieval uses A-MEM's link-following
search and returns one line per note with its date, context and tags.

## MemoryOS (`memoryos`)

BAI-LAB's hierarchical memory: recent turns sit in a short-term queue,
overflow is summarised into mid-term topic sessions, and sessions that get
"hot" feed an LLM-built user profile and knowledge lists. The adapter loads
`memoryos-pypi` from a git checkout pinned to `587ed77` (`MEMORYOS_SRC`); the
PyPI packages named `memoryos`/`MemoryOS` are a different project. Retrieval
returns what MemoryOS's `get_response` builds its prompt from, in that order:
short-term history, retrieved mid-term pages (7), profile, and user and
assistant knowledge (20 each), not its generated answer. Over the
4,000-character budget, the longest section loses its lowest-ranked lines
first. MemoryOS sets mid-term and
knowledge timestamps from the wall clock; only page timestamps follow the
story's dates.

## Write your own adapter

Subclass `MemoryAdapter`, keep every method synchronous, and register it.

```python
# src/ripplebench/adapters/mystore_adapter.py
import os

from ripplebench.adapters.base import AdapterUnavailable, MemoryAdapter, RetrievalResult


class MyStoreAdapter(MemoryAdapter):
    name = "mystore"
    required_env = ("MYSTORE_API_KEY",)
    packages = ("mystore",)                   # their versions are saved with every run

    def setup(self):
        super().setup()                       # checks required_env
        try:
            import mystore                    # import the SDK lazily
        except ImportError as exc:
            raise AdapterUnavailable("pip install mystore") from exc
        self.client = mystore.Client(api_key=os.environ["MYSTORE_API_KEY"])

    def start_scenario(self, scenario):
        self.ns = self.namespace(scenario)    # unique per run and scenario

    def ingest_session(self, session):
        # Keep the date: temporal order is the whole point of the benchmark.
        self.client.add(session.transcript(), user=self.ns)

    def finish_ingest(self):
        self.client.wait_until_indexed(user=self.ns)   # if writes are async

    def retrieve(self, question):
        hits = self.client.search(question, user=self.ns, limit=10)
        items = [h.text for h in hits]
        return RetrievalResult(context="\n".join(f"- {t}" for t in items)[:4000], items=items)

    def end_scenario(self):
        self.client.delete_user(self.ns)
```

Then add `"mystore": "ripplebench.adapters.mystore_adapter:MyStoreAdapter"` to
`ADAPTERS` in `src/ripplebench/adapters/__init__.py`.

Guidelines:

- **Isolation.** Store each scenario under `self.namespace(scenario)` and filter
  every read by it. Delete it in `end_scenario`.
- **Async SDKs.** Create a private loop in `setup()`
  (`self._loop = asyncio.new_event_loop()`), run calls with
  `self._loop.run_until_complete(...)`, and close it in `teardown()`. See
  `cognee_adapter.py`.
- **Background processing.** If writes are processed later, wait in
  `finish_ingest` with a timeout, so probes never run against half-built
  memory.
- **Context size.** Keep `context` under 4,000 characters, best matches first. On
  the `long` split the runner cuts anything longer.
- **Similarity cutoffs.** If the system drops matches below a fixed similarity,
  check that the value suits the embedding model in use.
- **Native answers.** Fill `native_answer` only when the product itself answers,
  and say in the docstring if answering changes stored state.
- **Tests.** Test with a fake SDK module in `sys.modules` (see
  `tests/test_adapters_products.py`), so the tests need no network or keys.
