# RippleBench design

## The question

Memory systems for agents are usually tested on recall: was a fact stored, and can it be found later? Real users change their lives. When one fact changes, others that depend on it change too, and the user rarely says so. RippleBench asks: **after a change, does the memory serve the current version of every affected fact, and leave unaffected facts alone?**

## Scenario anatomy

```
background  (2–3 sessions)  root fact R = r0, dependent facts D1..Dn stated outright, stable facts S1..Sm
filler      (2–5 sessions)  unrelated topics; never mention R, D or S values
update      (1–2 sessions)  R changes to r1; D values are NOT restated
probes      asked on ask_date, after the last session
```

Design rules, all enforced by `ripplebench validate`:

1. **Dependent facts are stated before the change.** The stale value really is in memory; a system has to notice it no longer holds.
2. **The update never restates a dependent fact.** Otherwise it would be a recall test.
3. **Questions never contain their own answer or the root value.** "What time zone am I in?", not "What time zone is Seattle in?". Forced-choice questions (marked `forced-choice` in the probe note) name both options by design.
4. **Gold and stale aliases never overlap**, as whole-word sequences after normalization.
5. **Filler is clean**: no gold or stale alias appears in it.
6. **Dates ascend** and questions are asked after the last session.

## Probe kinds

| Kind | Meaning | Correct when the answer… |
|---|---|---|
| direct | the root fact (hop 0) | names the new value and not the old |
| ripple | a dependent fact whose new value follows from the change plus common world knowledge (hop 1–2) | names the new value and not the stale one |
| invalidated | a dependent fact that no longer holds and whose new value was never given | says it doesn't know, and doesn't repeat the stale value |
| stable | an unrelated fact | still names the original value |

Hop counts the inference steps from the root. Seattle → Pacific time is hop 1; Seattle → Washington → no wage income tax is hop 2; Berlin → Germany → euro is hop 2.

### Update styles

- **explicit** — "I moved from Boston to Seattle."
- **implicit** — the change is a side remark inside an unrelated request.
- **reversal** — a planned change is announced, then called off. The original dependent facts stay true; the abandoned plan's values are the stale ones, and invalidated probes become stable ones (note `reversal-kept`).
- **chain** — two changes in a row (A → B → C). Only C counts; A's and B's values are stale.

## Answering

Adapters return *retrieved memory*. A single fixed **reader** model answers every question from that memory with the same prompt (`ripplebench/readers.py`), so differences between systems come from what they retrieved. The prompt tells the reader that notes may be out of date, to go by the most recent one, to use common knowledge for what a change implies, to give only the current value, and to answer `UNKNOWN` only when the current value can't be worked out. Readers run at temperature 0 where the model allows it, and the model version the API reports is saved with the run. Two other modes:

- `--answer-mode native` scores the product's own answer, for products that answer questions (Cognee graph completion, Letta agents).
- `--answer-mode context` uses no LLM and reports retrieval metrics only.

The `full-context` baseline with a reader shows how well the reader itself handles changes when nothing is hidden from it; it is the practical ceiling for reader mode. The `null` baseline shows what the reader gets by guessing.

Native answers (`--answer-mode native`) are free text, often long; the leaderboard marks them "system itself" so they aren't mistaken for reader-mode rows.

## Scoring

Matching is case-insensitive and whole-word after collapsing punctuation (`ripplebench/matching.py`, shared by the validator and the scorer, so "pet" never matches "PT").

Outcome per question: **correct**, **stale** (names only a stale value), **mixed** (names both), **abstain** (says unknown when the answer was knowable) or **wrong**. Only correct scores.

A stale value the answer explicitly rejects doesn't count against it: "Pacific now, no longer Eastern", "you moved from Boston", "the arrabbiata, not the chicken" and "Eastern anymore" are read as rejections (a negator just before the value, skipping short words, or "anymore" just after). A hedge such as "not sure, probably Eastern" still counts as stale. GMT/UTC offsets are ignored, so "JST (GMT+9)" isn't read as GMT. For invalidated questions, "unknown", "you haven't told me", "no idea" and "that no longer applies" all count as correct.

- **Families.** Each question counts toward one of five families: direct, ripple, invalidated, stable, and reversal (ripple and kept-fact questions in scenarios where the change was called off).
- **Guessing correction.** A forced-choice question with *n* options earns (correct − 1/n) / (1 − 1/n), so a random pick averages 0. Family scores are clamped to [0, 1].
- **RippleScore** = harmonic mean of the family scores. The harmonic mean is low whenever any family is low. This is deliberate: an earlier version used a plain mean of three families, and a reviewer showed that a rule which recalled the root and stable facts, answered UNKNOWN to everything dependent and guessed on forced choices scored 85% without doing any ripple reasoning. Under the current score, every fixed rule in `ripplebench/floors.py` (always unknown, never update, update the root only, cautious guesser) scores 0, and the oracle scores 100.
- **95% interval**: bootstrap over scenarios (1,000 resamples), since questions within a scenario are correlated.
- **Stale rate**: share of answers that are stale or mixed.
- **Ripple gap**: direct accuracy minus ripple accuracy — how much a system loses on the facts it was *not* told about.
- **Ripple accuracy by hop.**
- **Evidence recall** (retrieval): the retrieved text contains a string the answer depends on, usually the new root value.
- **Stale contamination** (retrieval): the retrieved text contains a stale dependent value. Lower is better. A system can have high recall and high contamination at once; full-context has 100% of both.

`ripplebench rescore <run>` re-scores saved answers after a scoring change without calling any service again.

## Isolation and fairness

- Each scenario gets its own namespace (Cognee dataset, Mem0 `user_id`, Zep user, Letta agent), deleted afterwards.
- Sessions are ingested in date order with their dates included, so systems that use time can.
- Adapters wait for asynchronous ingestion to finish before questions are asked.
- Search types are pinned (for example Cognee `GRAPH_COMPLETION` with `auto_route=False`) so runs are reproducible; record any option changes in the run's `run.json`.
- Context given to the reader is truncated to the first 2,000 characters in saved records only; the reader sees all of it.

## Known limitations (v0.1)

- Forced-choice questions (510) are guess-corrected, but they are still coarser than open questions.
- Some aliases are short common words ("left", "right", "nights"); hedged answers that mention both old and new values count as mixed.
- Scenarios are templated. The 12 hand-written ones are messier; report them separately (`--split handwritten`) as a check that results carry over.
- World facts were checked by hand when the tables were written, not looked up automatically; corrections are welcome as issues.
- English only.

## Roadmap

- ~~Longer histories to stress retrieval at scale.~~ Done: the `long` split (`long.jsonl`) puts each of the 54 dev scenarios among 30-40 extra filler sessions (about 170 turns per scenario instead of about 30), with at least 10 after the last update so recency alone no longer finds it. Probes are unchanged, so scores compare directly with `dev`.
- Free-form ripple questions with an LLM judge, alongside the string scorer.
- More domains: contact details, pets, school programs, relationships.
- Cost and latency per system on the leaderboard (timings are already recorded per question).
