# Build log

## 2026-12-28 (overnight build)

- Read related work (StaleBench, Supersede, MEME, StateChangeBench, DUNE, RippleEdits, LoCoMo, LongMemEval) and settled on what RippleBench adds: world-knowledge ripples, stale dependent facts stated outright, stable facts scored alongside, real products head to head.
- Data model (`schema.py`), shared matching (`matching.py`), validator, deterministic generator with six domains and four update styles.
- Dataset v0.1: 372 scenarios, 2,926 questions. Validator clean.
- Adapters: null, recency, bm25, full-context baselines; Cognee (local and cloud), Mem0, Zep, Letta. Product adapters checked against the installed SDK signatures (cognee 1.6.19, mem0ai 2.2.1, zep-cloud 4.2.0, letta-client 1.12.1) and unit-tested with fake SDKs. No live product runs yet: no keys were available.
- Runner with resume, error log and rescoring; scoring with RippleScore, bootstrap interval, stale rate, ripple gap, retrieval metrics; leaderboard renderer; CLI.
- First results: retrieval-only baselines on all data (see LEADERBOARD.md). BM25 retrieves a stale fact for 84% of questions.
- Tried Cognee with no key (local embeddings only): blocked in the build environment because the embedding model download from Hugging Face was refused by the network. Untested end to end.

## Next

- Live Cognee run on `mini`, then `test`, once `LLM_API_KEY` (or `COGNEE_API_KEY` + `COGNEE_SERVICE_URL`) is set as a repo secret.
- Reader-mode baselines (null, bm25, full-context) to calibrate the leaderboard; these need a reader key too.
- Mem0, Zep and Letta live runs once their keys exist.
