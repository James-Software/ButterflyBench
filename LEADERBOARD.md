# RippleBench leaderboard

RippleScore is the mean of five scores out of 100: the changed fact itself, facts whose new value *follows* from it, facts it makes *unknown*, facts it leaves alone (*unrelated*), and dependent facts when a change is *called off*. Forced-choice questions are corrected for guessing, so a coin flip scores 0 on them. Brackets show the 95% interval over scenarios.

Dataset v0.3.

**No product is ranked yet.** A ranking needs complete runs on the `long` split of the current dataset.

## Retrieval only (no reader)

Evidence recall: retrieved memory contains the current fact a question depends on. Stale contamination: retrieved memory contains an out-of-date fact (lower is better).

| System | Type | Split | Evidence recall | Stale contamination | Memory shown (tokens) | Questions |
|---|---|---|---|---|---|---|
| Keyword search (BM25) | method | long | 56.7 | 75.0 | 260 | 559 |
| Recent turns | method | long | 0.7 | 0.0 | 990 | 559 |
| No memory | method | long | 0.0 | 0.0 | 0 | 559 |
| Full conversation | method | long | can't run | can't run | – | 559 |
| Recent turns | method | all | 100.0 | 94.6 | 658 | 2,899 |
| Keyword search (BM25) | method | all | 54.0 | 73.5 | 66 | 2,899 |
| No memory | method | all | 0.0 | 0.0 | 0 | 2,899 |
| Full conversation | method | all | 100.0 | 94.6 | 658 | 2,899 |

## Runs that are not compared

These runs are kept for the record. Their numbers can't be set against the tables above.

| System | Split | RippleScore | Evidence recall | Why it isn't compared | Run |
|---|---|---|---|---|---|
| Keyword search (BM25) | long | **37.4** (32.7–41.9) | 43.7 | run on dataset v0.1; 8 of 419 answers came back blank | `bm25-long-reader-52372724757` |
| No memory | long | **20.0** (20.0–20.0) | 0.0 | run on dataset v0.1 | `null-long-reader-52372727617` |
| Cognee (pipeline=chunks, top_k=8) | long | – | 94.8 | run on dataset v0.1 | `cognee-long-context-52376679347` |
| Cognee (pipeline=chunks, top_k=8) | all | – | 99.9 | run on dataset v0.1 | `cognee-all-context-52260624576` |
| Full conversation | mini | **90.8** (87.4–94.7) | 100.0 | run on dataset v0.1; 12 of 188 answers came back blank | `full-context-mini-reader-52363077506` |
| MemoryOS | mini | **89.3** (86.2–92.5) | 99.5 | run on dataset v0.1; 16 of 188 answers came back blank | `memoryos-mini-reader-52383290504` |
| LangMem | mini | **85.4** (72.0–96.0) | 98.9 | run on dataset v0.1; 9 of 188 answers came back blank | `langmem-mini-reader-52383287544` |
| Cognee | mini | **83.2** (79.0–87.7) | 100.0 | run on dataset v0.1; 25 of 188 answers came back blank | `cognee-mini-reader-52383277886` |
| Letta V1 server | mini | **81.0** (74.7–87.5) | 100.0 | run on dataset v0.1; 26 of 188 answers came back blank | `letta-selfhosted-mini-reader-52383284698` |
| Mem0 | mini | **79.5** (73.5–85.4) | 92.6 | run on dataset v0.1; 14 of 188 answers came back blank | `mem0-oss-mini-reader-52383281818` |
| Graphiti | mini | **44.5** (34.3–55.6) | 51.6 | run on dataset v0.1; 6 of 188 answers came back blank | `graphiti-mini-reader-52378586807` |
| Keyword search (BM25) | mini | **39.2** (32.1–46.2) | 46.3 | run on dataset v0.1; 7 of 188 answers came back blank | `bm25-mini-reader-52363074219` |
| No memory | mini | **20.0** (20.0–20.0) | 0.0 | run on dataset v0.1 | `null-mini-reader-52363070715` |
