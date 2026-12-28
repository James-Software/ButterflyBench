# RippleBench leaderboard

RippleScore is the mean of three accuracies: the changed fact itself (direct), facts that should change because of it (ripple, pooling derived and invalidated facts), and facts that should not change (stable). Stale is the share of answers that repeat an out-of-date value. Higher is better except for Stale.

## Retrieval only (no reader)

Evidence recall: retrieved memory contains the current fact a question depends on. Stale contamination: retrieved memory contains an out-of-date fact (lower is better).

| System | Split | Evidence recall | Stale contamination | Probes |
|---|---|---|---|---|
| full-context | all | 100.0 | 100.0 | 2926 |
| bm25 | all | 51.1 | 84.1 | 2926 |
| recency | all | 43.7 | 3.3 | 2926 |
| null | all | 0.0 | 0.0 | 2926 |

