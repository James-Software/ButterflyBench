# Build log

## 2026-12-28 (overnight build)

- Read related work (StaleBench, Supersede, MEME, StateChangeBench, DUNE, RippleEdits, LoCoMo, LongMemEval) and settled on what RippleBench adds: world-knowledge ripples, stale dependent facts stated outright, stable facts scored alongside, real products head to head.
- Data model (`schema.py`), shared matching (`matching.py`), validator, deterministic generator with six domains and four update styles.
- Dataset v0.1: 372 scenarios, 2,926 questions (2,913 after round 2). Validator clean.
- Adapters: null, recency, bm25, full-context baselines; Cognee (local and cloud), Mem0, Zep, Letta. Product adapters checked against the installed SDK signatures (cognee 1.6.19, mem0ai 2.2.1, zep-cloud 4.2.0, letta-client 1.12.1) and unit-tested with fake SDKs. No live product runs yet: no keys were available.
- Runner with resume, error log and rescoring; scoring with RippleScore, bootstrap interval, stale rate, ripple gap, retrieval metrics; leaderboard renderer; CLI.
- First results: retrieval-only baselines on all data (see LEADERBOARD.md). BM25 retrieves a stale fact for 84% of questions.
- Tried Cognee with no key (local embeddings only): blocked in the build environment because the embedding model download from Hugging Face was refused by the network. Untested end to end.

## 2026-12-28 (round 2: review fixes)

An adversarial review of v0.1 found that a fixed rule (recall the root and stable facts, say UNKNOWN to every dependent fact, guess on forced choices) scored 85% RippleScore with no ripple reasoning, and that correct answers mentioning the old value ("Pacific, not Eastern") were scored as hedges. Fixes:

- Scoring: five families (direct, ripple, invalidated, stable, reversal), guess correction for forced-choice questions, harmonic mean. All fixed rules now score 0 (`ripplebench floors`), and a floors table is on the leaderboard.
- Matching: rejected stale values ("no longer Eastern", "moved from Boston") don't count against an answer; wider UNKNOWN phrasing; GMT/UTC offsets ignored.
- Reader: prompt no longer tells the reader to abstain on every derived fact; temperature 0; token limit on both providers; model version saved.
- Data: forced-choice `options` field; stale evidence on direct questions; many alias additions (times, shifts, commute minutes, cities, industries); wage-tax question reworded; probes dropped where "unknown" was the wrong answer (car sold) or the stale value still held (7am workout on a night shift); questions rewritten in the user's own voice; sister names fixed; debatable vegetarian dishes replaced; industry leak in company names removed. 2,913 questions.
- Adapters: Letta no longer shows run-time dates as if they were story dates; Zep keeps invalidated edges, marked, by default.

## 2026-12-28 (round 3: long split, first real Cognee run)

- New `long` split: the 54 dev scenarios with 30-40 extra filler chats each (142 new fillers), at least 10 of them after the last update. Recency retrieval drops from 36% evidence recall on dev to 0% on long; BM25 from 49% to 44%.
- Ran real Cognee (1.6.x) on GitHub's machines with no key, using its local embedding pipeline (`--opt pipeline=chunks top_k=8`, retrieval only), on all 372 scenarios (2.5 hours, no errors) and on the long split. All: 99.9% evidence recall, 94.7% stale contamination. Long: 94.8% / 92.4%. On short histories the top 8 chunks hold nearly everything, so this matches full-context; on long histories it still carries the stale facts along. Summaries are in `leaderboard/runs/`.

## 2026-12-28 (OpenRouter)

- Cognee can send its LLM calls to OpenRouter (`--opt llm=openrouter:<slug>`, or the workflow's `cognee_llm` input) with `OPENROUTER_API_KEY`. Per Cognee's docs this means LLM_PROVIDER=custom, an `openrouter/` model prefix and LLM_ENDPOINT=https://openrouter.ai/api/v1; embeddings are pinned to Cognee's local fastembed model so they don't fall back to OpenAI. Checked against cognee 1.6.19's own config classes.
- New `openrouter:<slug>` reader. Readers now record the token counts the API reports (`reader_usage` in summary.json).

## 2026-12-28 (first paid run, shards)

- First Cognee graph run (DeepSeek V4.1 Flash on OpenRouter for both Cognee and the reader): one scenario took about 6 minutes, because Cognee makes LLM calls for every chat it remembers. At that pace a full 372-scenario run is about 37 hours on one machine.
- The Benchmark workflow now splits a run across up to 20 parallel jobs (`shards` input) and merges them (`ripplebench merge`). `--shard i/n` does the same locally.
- The Cognee adapter now counts the tokens and cost of Cognee's own LLM calls (`adapter_usage` in summary.json), using litellm's callbacks.

## 2026-12-28 (every system, self-hosted)

- New open-source adapters, all on the same OpenRouter model and the same local embeddings (fastembed `pplx-embed-v1-0.6b`):
  - `mem0-oss`: Mem0's library (mem0ai 2.2.1) with on-disk Qdrant. Note: Mem0 OSS 2.x extraction is add-only, so old and new facts both stay searchable.
  - `graphiti`: Zep's open-source temporal graph engine (graphiti-core 1.0.1) on its embedded Relate store (1.0 dropped Kuzu). Invalidated edges are shown as "[no longer true]".
  - `letta-selfhosted`: Letta's server (letta 0.16.8, the last PyPI release that is the server) with Postgres + pgvector on the runner, and a small local OpenAI-compatible embedding server (`ripplebench/embed_server.py`).
- The workflow's `llm` input sets the memory system's own model for all of them (env `RIPPLEBENCH_LLM`).
- Reader-mode baselines on mini (DeepSeek V4.1 Flash reader): full-context 88.0, bm25 0, null 0. Cognee 45.6.
- The leaderboard marks each row as baseline, self-hosted or hosted.

## Next

- Live Cognee run on `mini`, then `test`, once `LLM_API_KEY` (or `COGNEE_API_KEY` + `COGNEE_SERVICE_URL`) is set as a repo secret.
- Reader-mode baselines (null, bm25, full-context) to calibrate the leaderboard; these need a reader key too.
- Mem0, Zep and Letta live runs once their keys exist.
