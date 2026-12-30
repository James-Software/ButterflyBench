# ButterflyBench design

## The question

Memory systems for agents are usually tested on recall: was a fact stored, and can it be found later? Real users change their lives. When one fact changes, others that depend on it change too, and the user rarely says so. ButterflyBench asks: **after a change, does the memory serve the current version of every affected fact, and leave unaffected facts alone?**

## Scenario anatomy

```
background  (2–3 sessions)  root fact R = r0, dependent facts D1..Dn stated outright, stable facts S1..Sm
filler      (2–5 sessions)  unrelated topics; never mention R, D or S values
other       (long: 3)       someone the user knows goes through the same kind of change
update      (1–2 sessions)  R changes to r1; D values are NOT restated
probes      asked on ask_date, after the last session
```

Design rules, all enforced by `butterflybench validate`:

1. **Dependent facts are stated before the change.** The stale value really is in memory; a system has to notice it no longer holds.
2. **The update never restates a dependent fact.** Otherwise it would be a recall test.
3. **Questions never contain their own answer or the root value.** "What time zone am I in?", not "What time zone is Seattle in?". Forced-choice questions (marked `forced-choice` in the probe note) name both options by design.
4. **Gold and stale aliases never overlap**, as whole-word sequences after normalization.
5. **Filler is clean**: no gold or stale alias appears in it, and no filler topic is a second answer to a stable question. A chat about learning guitar never appears in a scenario that asks which hobby or instrument the user took up.
6. **Other people's facts are wrong answers.** In `long`, a friend, a cousin and an old roommate go through the same kind of change, with their own dentist, manager or alarm. Nothing said about them is an accepted answer, an outdated one or an option of any question, so a memory that mixes people up is marked wrong and never right by accident.
7. **Dates ascend** and questions are asked after the last session.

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

Adapters return *retrieved memory*. A single fixed **reader** model answers every question from that memory with the same prompt (`butterflybench/readers.py`), so differences between systems come from what they retrieved. The prompt tells the reader that notes may be out of date, to go by the most recent one, to use common knowledge for what a change implies, to give only the current value, and to answer `UNKNOWN` only when the current value can't be worked out. Readers run at temperature 0 where the model allows it, and the model version and the hosts that served it are saved with the run. Two other modes:

- `--answer-mode native` scores the product's own answer, for products that answer questions (Cognee graph completion, Letta agents).
- `--answer-mode context` uses no LLM and reports retrieval metrics only.

The `full-context` baseline with a reader shows how well the reader itself handles changes when nothing is hidden from it; it is the practical ceiling for reader mode. The `null` baseline shows what the reader gets by guessing.

Blank answers. A reasoning model's thinking counts against its output limit, and a model that uses the whole limit thinking returns nothing. The reader gets 4,096 output tokens, an empty answer is asked again with twice the limit (up to three tries), and one that stays empty is recorded as **blank**. A blank scores 0, but it is a reader failure, so a run with more than 1% blanks is not compared with others.

Memory budget. A run can cap the memory the reader sees (`--context-budget`, in tokens counted as characters / 4); the `long` split uses 1,000 tokens by default, the same as the adapters' own 4,000-character limit and less than half of every long conversation. Retrieved memory over the budget is cut at a line boundary, keeping its order. Full-context is defined as the whole conversation, so it reports "can't run" instead of being cut. Full-context is the ceiling reference on the other splits, not a ranked entry.

Native answers (`--answer-mode native`) are free text, often long; the leaderboard marks them "system itself" so they aren't mistaken for reader-mode rows.

## Scoring

Matching is case-insensitive and whole-word after collapsing punctuation (`butterflybench/matching.py`, shared by the validator and the scorer, so "pet" never matches "PT").

Outcome per question: **correct**, **stale** (names only a stale value), **mixed** (names both), **abstain** (says unknown when the answer was knowable), **wrong**, or **blank** (the reader returned nothing). Only correct scores.

A stale value the answer explicitly rejects doesn't count against it: "Pacific now, no longer Eastern", "you moved from Boston", "the arrabbiata, not the chicken" and "Eastern anymore" are read as rejections (a negator just before the value, skipping short words, or "anymore" just after). A hedge such as "not sure, probably Eastern" still counts as stale. GMT/UTC offsets are ignored, so "JST (GMT+9)" isn't read as GMT. For invalidated questions, "unknown", "you haven't told me", "no idea" and "that no longer applies" all count as correct.

- **Families.** Each question counts toward one of five families: direct, ripple, invalidated, stable, and reversal (ripple and kept-fact questions in scenarios where the change was called off).
- **Guessing correction.** A forced-choice question with *n* options earns 1 when right and −1/(n − 1) when wrong, so a random pick averages 0. Saying "unknown" is not a pick and earns 0. Family scores are clamped to [0, 1].
- **ButterflyScore** = mean of the five family scores. Every family counts the same however many questions it has, so the many stable questions can't hide failures on the changed ones. A run that lacks a family gets no score. Fixed rules in `butterflybench/floors.py` mark the scale: always unknown 20, never update 45, recall everything but work out nothing 60, answer "unknown" to every dependent fact (or guess between options) about 70, the oracle 100. The scores of all five on the ranked split are in `leaderboard/board.json`. Read the family scores next to the total, since two systems can reach the same mean in different ways.
- **95% interval**: bootstrap over scenarios (2,000 resamples), since questions within a scenario are correlated. Resampling keeps the number of scenarios of each update style, so every resample has all five families.
- **Paired difference**: two runs are compared on the same resampled scenarios, which cancels out how hard each scenario is. A difference is *clear* when its 95% interval excludes 0.
- **Stale rate**: share of answers that are stale or mixed.
- **Ripple gap**: direct accuracy minus ripple accuracy — how much a system loses on the facts it was *not* told about.
- **Ripple accuracy by hop.**
- **Evidence recall** (retrieval): the retrieved text contains a string the answer depends on, usually the new root value.
- **Stale contamination** (retrieval): the retrieved text contains a stale dependent value. Lower is better. A system can have high recall and high contamination at once; full-context has 100% of both.

`butterflybench rescore <run>` re-scores saved answers after a scoring change without calling any service again.

## Ranking

- Only memory products are ranked. Plain methods, the full conversation and the fixed rules are reference lines.
- Only splits where no conversation fits in the memory budget are ranked. A short conversation can be handed back whole, and then the score measures the reader: on the short splits, simply returning the most recent turns has 100% evidence recall.
- A product's rank is 1 plus the number of products with a clearly higher score. Products the data can't tell apart share a rank, and a product with nothing to compare it with has none.
- Products that share first place on `long` can run the [tiebreaker](TIEBREAKER.md), 360 new stories. It alone decides the order of the products in it, and `long` decides every other pair. A score is shown with the stories it comes from, because the two sets ran on different hosts and can't be set against each other.
- A run is compared only when it covers its whole split on the current story files, uses the split's memory budget, has at most 1% blank answers, and records which version of the product ran. Self-hosted products must also have run on the benchmark's own LLM, `deepseek/deepseek-v4.1-flash-1214`: a dated model, because an undated name can change underneath a run. Everything else is listed with its reason.
- Runs of the same product version, options and driving code are repeats. Their scores are averaged, each resample redraws the runs as well as the scenarios, and every repeat counts: a run is only replaced by one with a newer setup.
- That LLM thinks before it answers, at its default level, `high`, both inside the products and as the reader. Neither the benchmark nor any ranked product sets another level.
- Each reader has its own ranking. `butterflybench reanswer` puts the same retrieved memory in front of another reader, which shows whether an order depends on the model that reads.
- Each entry shows how much text the reader saw, what share of the conversation that is, and search and storage time. Times also depend on the machine, so a run that wasn't on GitHub's says where it ran (`butterflybench publish --machine`).
- Each entry shows what the product's own LLM calls cost, and the tokens they read and wrote, per 1,000 sessions stored. The searches are included. This is not part of the score. Self-hosted products pay the same prices on the same host, so their costs differ only in how much they make the LLM read and write. Tokens read include text the host had cached, which it sells for less. A hosted product's cost is what its vendor charges, and its memory's tokens aren't reported.
- A story that a run dropped partway is left out of its cost. `butterflybench publish --parts` takes the run's shards from every workflow run it took and counts only stretches in which every story finished at the first try. The entry says how many stories that is. A run that was carried on and published without its parts shows no cost.

`butterflybench leaderboard` applies these rules and writes `LEADERBOARD.md` and `leaderboard/board.json`; a test checks that both match `leaderboard/runs`.

## Isolation and fairness

- Products return their best matches. A similarity cutoff that a product set for another embedding model is turned off, because the same number means something else with the shared one.
- Each scenario gets its own namespace (Cognee dataset, Mem0 `user_id`, Zep user, Letta agent), deleted afterwards.
- Sessions are ingested in date order with their dates included, so systems that use time can.
- Adapters wait for asynchronous ingestion to finish before questions are asked.
- Search types are pinned (for example Cognee `HYBRID_COMPLETION`, its default) so runs are reproducible.
- Every run saves its `provenance`: product version, LLM, the host it was pinned to and the hosts that served it, embedding model, reader settings and prompt hash, story-file hash, a hash of the driving code, and the repo commit. A run can't be resumed or merged across a change in any of these. `environment.json` lists every installed package.
- OpenRouter serves one model from many hosts, at different precisions. Every product's calls and the reader's go to the same one (`MEMORY_HOST` in `src/butterflybench/relay.py`), and a run on another host is not compared. The tiebreaker has its own host (`SPLIT_HOSTS`). The hosts that answered are recorded as well.
- Every system, plain methods included, may return up to 4,000 characters per question.
- A scenario that fails (a crash, or an LLM call that never came through) is tried once more at the end of the run. Scenarios that still fail are counted, and the run is not compared.
- Records keep everything the reader saw, so `butterflybench reanswer` can put the same memory in front of another reader. Published runs keep every answer without the retrieved text.
- `long` is built from test scenarios. Tune adapters on `mini` and `dev`.

## Known limitations

- Long conversations are about 3,200 tokens, far shorter than months of real use. They separate systems that select from systems that return everything, but they don't test memory at the scale of hundreds of thousands of tokens. The memory budget is about a third of such a conversation, which suits searching it word for word: `vector` does that without a product or an LLM, and the leaderboard compares every product with it.
- For a system that was run once, the interval covers which scenarios were asked, not how much its own LLM varies from run to run. With two or three runs that variation is counted, but only roughly.
- Paired comparisons are not corrected for the number of pairs.
- Results depend on the shared LLM and embedding model. A product tuned for other models may do better with them.
- Dependent facts need common world knowledge, which the reader has. ButterflyScore measures memory and reader together; evidence recall and stale contamination measure retrieval alone.
- Forced-choice questions (510) are guess-corrected, but they are still coarser than open questions.
- Some aliases are short common words ("left", "right", "nights"); hedged answers that mention both old and new values count as mixed.
- Scenarios are templated. The 12 LLM-generated ones are messier; report them separately (`--split handwritten`) as a check that results carry over.
- World facts are right for December 2026 and can change. Time zones are compared with the IANA database on every push, and `scripts/check_facts.py` compares countries, cities and companies with Wikidata. Which states tax wages and emergency numbers aren't checked against a database.
- English only.
