# Tiebreaker: Cognee, Mem0 and Letta

On the `long` split, Cognee (88.9), Mem0 (86.2) and Letta (83.2) are too close to rank. This is a second test of those three on new stories. The rules below were published before the stories existed.

## Result

**Cognee is first. Letta and Mem0 are still tied for second.** Every run finished all 360 stories, with no blank answers.

| Rank | | ButterflyScore | 95% interval |
|---|---|---|---|
| 1 | Cognee | 89.3 | 87.4 to 91.1 |
| 2 | Letta | 84.0 | 81.5 to 86.4 |
| 2 | Mem0 | 83.5 | 81.4 to 85.7 |
| | Search by meaning, for comparison | 88.4 | 86.5 to 90.2 |

| Pair | Difference | 95% interval | Clear winner |
|---|---|---|---|
| Cognee − Letta | +5.3 | +2.9 to +7.7 | yes |
| Cognee − Mem0 | +5.8 | +4.1 to +7.7 | yes |
| Letta − Mem0 | +0.5 | −2.3 to +3.3 | no |
| Cognee − search by meaning | +0.9 | −0.5 to +2.2 | no |
| Letta − search by meaning | −4.4 | −6.9 to −1.9 | yes |
| Mem0 − search by meaning | −4.9 | −6.8 to −2.9 | yes |

Search by meaning isn't a memory product. It finds the original chats closest to the question and makes no AI calls of its own. Cognee isn't clearly better than it here, and it is clearly better than Letta and Mem0. These conversations are short, so this may not hold for longer ones.

The full table is in [LEADERBOARD.md](../LEADERBOARD.md), and every answer is in `leaderboard/runs/`.

## Stories

- 360 new stories, made by the same program as the `long` split: 15 for each of the 24 pairs of topic and way of telling the change.
- They come from one public random number, [round 6772166 of drand](https://api.drand.sh/public/6772166), published at 2026-12-30 02:00:00 UTC. These rules were published 40 minutes earlier. If a story can't be built from it, the next round is used, and that is noted here.
- `python -m butterflybench.generate.tiebreak` builds the stories from that number. They are in `data/butterflybench-v0.3/tiebreak.jsonl`, with 2,806 questions.

## Setup

The same for all three, and the same as on the `long` split apart from the host of the AI.

| | |
|---|---|
| Versions | Cognee 1.6.21, Mem0 2.2.1, Letta 0.16.8 |
| Settings | the adapters as they are now, with no options |
| AI, for memory and answers | `deepseek/deepseek-v4.1-flash-1214` at its default thinking level, from Pareto Inference at 8-bit precision (see below) |
| Embedding model | `perplexity-ai/pplx-embed-v1-0.6b` |
| Memory shown per question | at most 1,000 tokens |
| Runs | one each, plus search by meaning for comparison |

Speed and cost are reported but don't count toward the score. A run that stops, for example at a time limit, carries on where it was, so a slow product loses nothing. A story that fails is tried once more, as in every run. Any fix to an adapter after the first run starts means all three run again.

**Change on December 30, before anyone looked at a score.** The first runs used the `long` split's host, Ornn. It stopped serving the model on OpenRouter after 16 Cognee stories, 18 Mem0 stories and 13 Letta stories. Those don't count, and all three start over on Pareto Inference: of the hosts at the same precision, up all day and with every feature the products use, it is the cheapest for these runs. The model, the stories and the other rules are the same. Scores here can't be set directly against those on the `long` split.

## Deciding

- The score, the paired comparison and the rank work as described in [DESIGN.md](DESIGN.md): one product is ahead of another when the 95% interval of their difference excludes 0. Otherwise they stay tied.
- Only the new stories count. The 72 old ones are not added in.
- The result is published whatever it is. No stories are added afterwards.

## What to expect

If the gaps on the `long` split are real, the chance of a clear winner is about 98% for Cognee and Letta, 79% for Cognee and Mem0, and 55% for Mem0 and Letta. Real gaps are often smaller than first measured, so ties may remain.

LangMem (78.3) is not in this test, and Letta isn't clearly ahead of it on the `long` split. So this test orders these three, and doesn't show that they are the best three.
