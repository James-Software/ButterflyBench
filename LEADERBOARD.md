# RippleBench leaderboard

RippleScore is the harmonic mean of five family scores: the changed fact itself (direct), facts whose new value follows from it (ripple), facts it makes unknown (invalidated), facts it should leave alone (stable), and dependent facts when a change is called off (reversal). Forced-choice questions are corrected for guessing, so a coin flip scores 0 on them. The harmonic mean is low whenever any family is low, so a system has to handle all five. Stale is the share of answers that repeat an out-of-date value (lower is better).

**Ceiling.** Full conversation gives the reader every message, so it shows how close a memory system gets to remembering everything. It is a reference line, not a ranked entry.

| System | Type | Split | Answered by | RippleScore (95% CI) | Direct | Ripple hop 1 | Ripple hop 2 | Invalidated | Stable | Reversal | Stale | Questions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Full conversation | method | long | openrouter:deepseek/deepseek-v4.1-flash | can't run | – | – | – | – | – | – | – | 419 |
| Full conversation | method | mini | openrouter:deepseek/deepseek-v4.1-flash | **88.0** (81.2–93.8) | 100.0 | 77.3 | 86.4 | 75.0 | 96.9 | 91.7 | 1.6 | 188 |

## Memory systems

| System | Type | Split | Answered by | RippleScore (95% CI) | Direct | Ripple hop 1 | Ripple hop 2 | Invalidated | Stable | Reversal | Stale | Questions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MemoryOS | self-hosted | mini | openrouter:deepseek/deepseek-v4.1-flash | **87.8** (83.2–91.8) | 100.0 | 90.9 | 79.5 | 71.9 | 92.2 | 95.8 | 1.1 | 188 |
| LangMem | self-hosted | mini | openrouter:deepseek/deepseek-v4.1-flash | **81.5** (0.0–95.2) | 91.7 | 90.9 | 79.5 | 96.9 | 89.1 | 58.3 | 2.7 | 188 |
| Cognee | self-hosted | mini | openrouter:deepseek/deepseek-v4.1-flash | **76.2** (65.3–85.4) | 100.0 | 77.3 | 59.1 | 50.0 | 95.3 | 95.8 | 2.7 | 188 |
| Letta | self-hosted | mini | openrouter:deepseek/deepseek-v4.1-flash | **70.3** (42.7–84.4) | 91.7 | 45.5 | 43.2 | 59.4 | 96.9 | 95.8 | 2.7 | 188 |
| Mem0 | self-hosted | mini | openrouter:deepseek/deepseek-v4.1-flash | **69.8** (53.3–80.0) | 100.0 | 59.1 | 27.3 | 62.5 | 95.3 | 83.3 | 8.0 | 188 |
| Graphiti | self-hosted | mini | openrouter:deepseek/deepseek-v4.1-flash | **0.0** (0.0–27.9) | 58.3 | 18.2 | 0.0 | 50.0 | 71.9 | 22.9 | 16.5 | 188 |

## Plain methods

| System | Type | Split | Answered by | RippleScore (95% CI) | Direct | Ripple hop 1 | Ripple hop 2 | Invalidated | Stable | Reversal | Stale | Questions |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Keyword search (BM25) | method | long | openrouter:deepseek/deepseek-v4.1-flash | **0.0** (0.0–2.2) | 31.5 | 0.0 | 0.0 | 32.9 | 68.1 | 52.6 | 27.2 | 419 |
| No memory | method | long | openrouter:deepseek/deepseek-v4.1-flash | **0.0** (0.0–0.0) | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 419 |
| Keyword search (BM25) | method | mini | openrouter:deepseek/deepseek-v4.1-flash | **0.0** (0.0–18.7) | 29.2 | 0.0 | 0.0 | 21.9 | 78.1 | 66.7 | 28.2 | 188 |
| No memory | method | mini | openrouter:deepseek/deepseek-v4.1-flash | **0.0** (0.0–0.0) | 0.0 | 0.0 | 0.0 | 100.0 | 0.0 | 0.0 | 0.0 | 188 |

Family scores are guess-corrected and clamped to 0–100.

## Reference floors

What fixed answering rules score on the full dataset, using the question labels instead of memory. Every real system should beat these.

| Rule | RippleScore |
|---|---|
| always-unknown | 0.0 |
| never-update | 0.0 |
| root-only | 0.0 |
| cautious-guesser | 0.0 |
| oracle (sanity check) | 100.0 |

## Retrieval only (no reader)

Evidence recall: retrieved memory contains the current fact a question depends on. Stale contamination: retrieved memory contains an out-of-date fact (lower is better).

| System | Type | Split | Evidence recall | Stale contamination | Questions |
|---|---|---|---|---|---|
| Full conversation | method | all | 100.0 | 94.7 | 2913 |
| Cognee (pipeline=chunks, top_k=8) | self-hosted | all | 99.9 | 94.7 | 2913 |
| Keyword search (BM25) | method | all | 53.7 | 74.0 | 2913 |
| Recent turns | method | all | 42.3 | 2.6 | 2913 |
| No memory | method | all | 0.0 | 0.0 | 2913 |
| Cognee (pipeline=chunks, top_k=8) | self-hosted | long | 94.8 | 92.4 | 419 |
| Keyword search (BM25) | method | long | 43.7 | 68.1 | 419 |
| Full conversation | method | long | can't run | can't run | 419 |
| No memory | method | long | 0.0 | 0.0 | 419 |
| Recent turns | method | long | 0.0 | 0.0 | 419 |

