# RippleBench leaderboard

RippleScore is the harmonic mean of five family scores: the changed fact itself (direct), facts whose new value follows from it (ripple), facts it makes unknown (invalidated), facts it should leave alone (stable), and dependent facts when a change is called off (reversal). Forced-choice questions are corrected for guessing, so a coin flip scores 0 on them. The harmonic mean is low whenever any family is low, so a system has to handle all five. Stale is the share of answers that repeat an out-of-date value (lower is better).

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

| System | Split | Evidence recall | Stale contamination | Questions |
|---|---|---|---|---|
| full-context | all | 100.0 | 94.7 | 2913 |
| full-context | long | 100.0 | 92.4 | 419 |
| cognee (pipeline=chunks, top_k=8) | all | 99.9 | 94.7 | 2913 |
| cognee (pipeline=chunks, top_k=8) | long | 94.8 | 92.4 | 419 |
| bm25 | all | 53.7 | 74.0 | 2913 |
| bm25 | long | 43.7 | 68.1 | 419 |
| recency | all | 42.3 | 2.6 | 2913 |
| null | all | 0.0 | 0.0 | 2913 |
| recency | long | 0.0 | 0.0 | 419 |

