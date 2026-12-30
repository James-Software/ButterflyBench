# ButterflyBench leaderboard

ButterflyScore is the mean of five scores out of 100: the changed fact itself, facts whose new value *follows* from it, facts it makes *unknown*, facts it leaves alone (*unrelated*), and dependent facts when a change is *called off*. Forced-choice questions are corrected for guessing, so a coin flip scores 0 on them. Brackets show the 95% interval over scenarios. *AI cost* is what a product's own LLM calls cost per 1,000 sessions it stores, and is not part of the score.

Dataset v0.3.

## Ranking

| Rank | System | ButterflyScore | Scenarios |
|---|---|---|---|
| 1 | Cognee | **89.3** | 360 (`tiebreak`) |
| 2 | Letta V1 server | **84.0** | 360 (`tiebreak`) |
| 2 | Mem0 | **83.5** | 360 (`tiebreak`) |
| 3 | LangMem | **78.3** | 72 (`long`) |
| 5 | Graphiti | **64.8** | 72 (`long`) |
| 6 | MemoryOS | **57.3** | 72 (`long`) |

Every product ran the `long` split. The ones that were too close to call there also ran the [tiebreaker](docs/TIEBREAKER.md), which alone decides their order. Compare scores only within one split.

## Compared: long split, answered by openrouter:deepseek/deepseek-v4.1-flash-1214

72 scenarios, 559 questions, conversations of about 3,201 tokens. A system may show the reader at most 1,000 tokens of memory. Rank is 1 plus the number of products that score clearly higher (95% interval of the paired difference excludes 0), so products the data can't tell apart share a rank. Self-hosted products and the reader use the model's default thinking level, high.

| Rank | System | Type | ButterflyScore | AI cost | Changed | Follows | Now unknown | Unrelated | Called off | Stale answers |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Cognee | self-hosted | **88.9** (84.5–93.0) | $0.61 | 100.0 | 72.7 | 86.2 | 100.0 | 85.5 | 6.6 |
| 1 | Mem0 | self-hosted | **86.2** (81.8–90.3) | $0.15 | 98.6 | 63.7 | 73.4 | 98.9 | 96.4 | 10.0 |
| 1 | Letta V1 server | self-hosted | **83.2** (78.3–88.1) | $0.52 | 88.9 | 60.9 | 66.0 | 100.0 | 100.0 | 12.2 |
| 3 | LangMem | self-hosted | **78.3** (72.6–83.4) | $1.35 | 93.1 | 66.4 | 68.1 | 89.0 | 74.7 | 10.9 |
| 5 | Graphiti | self-hosted | **64.8** (59.9–70.0) | $1.08 | 86.1 | 27.3 | 47.9 | 86.8 | 75.9 | 18.6 |
| 6 | MemoryOS | self-hosted | **57.3** (53.7–62.0) | $0.14 | 77.8 | 2.3 | 29.8 | 95.6 | 80.7 | 30.8 |

For reference:

| System | Type | ButterflyScore | AI cost | Changed | Follows | Now unknown | Unrelated | Called off | Stale answers |
|---|---|---|---|---|---|---|---|---|---|
| Search by meaning (embeddings) | method | **87.6** (83.9–91.0) | $0.00 | 100.0 | 72.7 | 81.9 | 98.9 | 84.3 | 8.1 |
| Keyword search (BM25) | method | **46.0** (41.2–51.7) | $0.00 | 41.7 | 7.8 | 38.3 | 78.6 | 63.9 | 25.4 |
| Remembers everything it was told, works out nothing | reference | **60.0** | – | – | – | – | – | – | – |
| Never updates anything | reference | **45.0** | – | – | – | – | – | – | – |
| Answers "unknown" to every fact that depends on the change, or guesses between options | reference | **69.8** | – | – | – | – | – | – | – |
| Always answers "unknown" | reference | **20.0** | – | – | – | – | – | – | – |

Paired differences:

| Comparison | Difference (95% interval) | Clear? |
|---|---|---|
| Cognee − Mem0 | +2.7 (-1.6 to +6.8) | no |
| Cognee − Letta V1 server | +5.7 (-0.8 to +12.0) | no |
| Cognee − LangMem | +10.6 (+3.3 to +18.0) | yes |
| Cognee − Graphiti | +24.1 (+17.4 to +30.4) | yes |
| Cognee − MemoryOS | +31.6 (+26.3 to +35.9) | yes |
| Mem0 − Letta V1 server | +3.0 (-3.7 to +9.1) | no |
| Mem0 − LangMem | +7.9 (+1.0 to +15.4) | yes |
| Mem0 − Graphiti | +21.4 (+15.6 to +27.1) | yes |
| Mem0 − MemoryOS | +28.9 (+23.7 to +33.4) | yes |
| Letta V1 server − LangMem | +4.9 (-2.4 to +12.6) | no |
| Letta V1 server − Graphiti | +18.4 (+10.7 to +25.7) | yes |
| Letta V1 server − MemoryOS | +25.9 (+19.3 to +31.9) | yes |
| LangMem − Graphiti | +13.4 (+5.9 to +20.5) | yes |
| LangMem − MemoryOS | +21.0 (+13.7 to +27.0) | yes |
| Graphiti − MemoryOS | +7.6 (+1.5 to +12.9) | yes |

Each product against plain search, which looks through the conversation itself and makes no LLM calls:

| Comparison | Difference (95% interval) | Clear? |
|---|---|---|
| Cognee − Search by meaning (embeddings) | +1.3 (-1.2 to +4.1) | no |
| Mem0 − Search by meaning (embeddings) | -1.4 (-5.3 to +2.7) | no |
| Letta V1 server − Search by meaning (embeddings) | -4.4 (-9.8 to +1.2) | no |
| LangMem − Search by meaning (embeddings) | -9.3 (-15.8 to -3.2) | yes |
| Graphiti − Search by meaning (embeddings) | -22.8 (-29.1 to -16.4) | yes |
| MemoryOS − Search by meaning (embeddings) | -30.3 (-34.4 to -25.4) | yes |

What ran:

| System | Version | Its own LLM | Runs | Score of each run |
|---|---|---|---|---|
| Cognee | cognee 1.6.21 | openrouter:deepseek/deepseek-v4.1-flash-1214 | 1 | [88.9](https://github.com/James-Software/ButterflyBench/actions/runs/52572464614) |
| Mem0 | mem0ai 2.2.1 | openrouter:deepseek/deepseek-v4.1-flash-1214 | 1 | [86.2](https://github.com/James-Software/ButterflyBench/actions/runs/52572459478) |
| Letta V1 server | letta 0.16.8, letta-client 1.12.1 | openrouter:deepseek/deepseek-v4.1-flash-1214 | 1 | [83.2](https://github.com/James-Software/ButterflyBench/actions/runs/52460550523) |
| LangMem | langmem 0.0.30, langgraph 1.3.6 | openrouter:deepseek/deepseek-v4.1-flash-1214 | 1 | [78.3](https://github.com/James-Software/ButterflyBench/actions/runs/52572475309) |
| Graphiti | graphiti-core 1.0.1 | openrouter:deepseek/deepseek-v4.1-flash-1214 | 1 | [64.8](https://github.com/James-Software/ButterflyBench/actions/runs/52604459329) |
| MemoryOS | memoryos git.587ed7755c7aed179965792830ff1b5ad9a6fa92 | openrouter:deepseek/deepseek-v4.1-flash-1214 | 1 | [57.3](https://github.com/James-Software/ButterflyBench/actions/runs/52572470328) |

Speed (medians) and tokens. The tokens are what the product's own LLM read and wrote per 1,000 sessions of about 44 words, thinking included:

| System | Memory shown (tokens) | Share of conversation | Search (s) | Storing a story (s) | Tokens read | Tokens written | Cost and tokens measured on |
|---|---|---|---|---|---|---|---|
| Cognee | 1,000 | 31% | 1.27 | 1567.9 | 2.9M | 2.7M | 58 of 72 scenarios |
| Mem0 | 725 | 23% | 0.58 | 364.5 | 8.6M | 0.4M | 46 of 72 scenarios |
| Letta V1 server | 945 | 29% | 0.14 | 378.1 | 39.9M | 0.9M | 72 of 72 scenarios |
| LangMem | 1,000 | 31% | 0.48 | 2515.0 | 5.8M | 5.6M | 64 of 72 scenarios |
| Graphiti | 882 | 27% | 0.24 | 1451.0 | 9.3M | 4.2M | 72 of 72 scenarios |
| MemoryOS | 898 | 28% | 0.72 | 387.6 | 1.0M | 0.5M | 72 of 72 scenarios |
| Search by meaning (embeddings) | 959 | 30% | 0.55 | 42.7 | 0 | 0 | 72 of 72 scenarios |
| Keyword search (BM25) | 260 | 8% | 0.00 | 0.0 | 0 | 0 | 72 of 72 scenarios |

Graphiti ran on boat.dev instead of GitHub's machines, so its times may differ for that reason too.

## Compared: tiebreak split, answered by openrouter:deepseek/deepseek-v4.1-flash-1214

360 scenarios, 2,806 questions, conversations of about 3,209 tokens. A system may show the reader at most 1,000 tokens of memory. Rank is 1 plus the number of products that score clearly higher (95% interval of the paired difference excludes 0), so products the data can't tell apart share a rank. Self-hosted products and the reader use the model's default thinking level, high.

| Rank | System | Type | ButterflyScore | AI cost | Changed | Follows | Now unknown | Unrelated | Called off | Stale answers |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | Cognee | self-hosted | **89.3** (87.4–91.1) | $0.61 | 98.1 | 75.2 | 80.9 | 99.3 | 93.2 | 7.3 |
| 2 | Letta V1 server | self-hosted | **84.0** (81.5–86.4) | $0.57 | 89.2 | 62.2 | 71.5 | 99.9 | 97.2 | 12.0 |
| 2 | Mem0 | self-hosted | **83.5** (81.4–85.7) | $0.14 | 96.7 | 58.7 | 75.0 | 98.6 | 88.6 | 11.4 |

For reference:

| System | Type | ButterflyScore | AI cost | Changed | Follows | Now unknown | Unrelated | Called off | Stale answers |
|---|---|---|---|---|---|---|---|---|---|
| Search by meaning (embeddings) | method | **88.4** (86.5–90.2) | $0.00 | 96.9 | 71.9 | 84.8 | 98.7 | 89.9 | 7.5 |
| Remembers everything it was told, works out nothing | reference | **60.0** | – | – | – | – | – | – | – |
| Never updates anything | reference | **45.0** | – | – | – | – | – | – | – |
| Answers "unknown" to every fact that depends on the change, or guesses between options | reference | **69.5** | – | – | – | – | – | – | – |
| Always answers "unknown" | reference | **20.0** | – | – | – | – | – | – | – |

Paired differences:

| Comparison | Difference (95% interval) | Clear? |
|---|---|---|
| Cognee − Letta V1 server | +5.3 (+2.9 to +7.7) | yes |
| Cognee − Mem0 | +5.8 (+4.1 to +7.7) | yes |
| Letta V1 server − Mem0 | +0.5 (-2.3 to +3.3) | no |

Each product against plain search, which looks through the conversation itself and makes no LLM calls:

| Comparison | Difference (95% interval) | Clear? |
|---|---|---|
| Cognee − Search by meaning (embeddings) | +0.9 (-0.5 to +2.2) | no |
| Letta V1 server − Search by meaning (embeddings) | -4.4 (-6.9 to -1.9) | yes |
| Mem0 − Search by meaning (embeddings) | -4.9 (-6.8 to -2.9) | yes |

What ran:

| System | Version | Its own LLM | Runs | Score of each run |
|---|---|---|---|---|
| Cognee | cognee 1.6.21 | openrouter:deepseek/deepseek-v4.1-flash-1214 | 1 | [89.3](https://github.com/James-Software/ButterflyBench/actions/runs/52770155800) |
| Letta V1 server | letta 0.16.8, letta-client 1.12.1 | openrouter:deepseek/deepseek-v4.1-flash-1214 | 1 | [84.0](https://github.com/James-Software/ButterflyBench/actions/runs/52855447373) |
| Mem0 | mem0ai 2.2.1 | openrouter:deepseek/deepseek-v4.1-flash-1214 | 1 | [83.5](https://github.com/James-Software/ButterflyBench/actions/runs/52808997138) |

Speed (medians) and tokens. The tokens are what the product's own LLM read and wrote per 1,000 sessions of about 44 words, thinking included:

| System | Memory shown (tokens) | Share of conversation | Search (s) | Storing a story (s) | Tokens read | Tokens written | Cost and tokens measured on |
|---|---|---|---|---|---|---|---|
| Cognee | 1,000 | 31% | 1.20 | 1631.9 | 2.8M | 2.7M | 88 of 360 scenarios |
| Letta V1 server | 951 | 29% | 0.13 | 524.0 | 40.6M | 1.0M | 61 of 360 scenarios |
| Mem0 | 753 | 23% | 0.61 | 357.9 | 8.6M | 0.4M | 50 of 360 scenarios |
| Search by meaning (embeddings) | 960 | 30% | 0.50 | 35.9 | 0 | 0 | 360 of 360 scenarios |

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

| System | Split | ButterflyScore | Evidence recall | Why it isn't compared | Run |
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
