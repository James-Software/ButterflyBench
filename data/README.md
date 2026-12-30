# ButterflyBench data, v0.3

License: CC BY 4.0. All people and conversations are fictional. Company names in `job_change` are real because the ripple questions depend on public facts about them.

## Files

| File | Scenarios | Use |
|---|---|---|
| `mini.jsonl` | 24 | one per domain × update style, taken from dev; for quick, cheap runs |
| `dev.jsonl` | 54 | tuning and debugging |
| `test.jsonl` | 306 | held-out scenarios; the source of `long` |
| `handwritten.jsonl` | 12 | messier, LLM-generated conversations; report separately |
| `long.jsonl` | 72 | ranked results: three test scenarios per domain × update style (id + `-long`), each buried in 30-40 extra filler sessions, at least 10 of them after the last update, and three sessions about other people; same questions |
| `tiebreak.jsonl` | 360 | new stories made like `long`, 15 per domain × update style, for [one comparison](../docs/TIEBREAKER.md); `tiebreak-seed.json` is the random number they come from |

On `long`, `butterflybench run` caps the memory the reader sees at 1,000 tokens (`--context-budget`, chars / 4). Every long conversation is more than twice that, so full-context reports "can't run"; other systems' retrieved memory is cut at a line boundary when it is over the budget (`truncated` in each record). `--context-budget 0` lifts the cap, which lets full-context run as a ceiling.

`butterflybench run --split all` loads dev, test and handwritten (not mini, which is inside dev, and not long, which repeats test's probes).

In `long.jsonl` every original session keeps its id, date and place in the order; the added filler sessions have ids ending `-fNN` and are drawn without repeats from `FILLERS` and `LONG_FILLERS` in `src/butterflybench/generate/templates.py`, skipping any that mention a probe alias or a name from `world.py`, or whose topic would be a second answer to a stable question (`COMPETING_FILLER`). 

Sessions of kind `other` (ids ending `-oNN`, one before the last update and two after it) are about a friend, cousin or old roommate who goes through the same kind of change as the user, with details of the kinds the questions ask about: their dentist, manager or alarm. They contain no accepted or outdated answer and no option of any question, so answering with someone else's fact is always marked wrong. They come from `src/butterflybench/generate/others.py`.

`ask_date` moves later only when added sessions run past it. The validator checks each long scenario against its test original.

## Format

One scenario per line. Fields are defined in `src/butterflybench/schema.py`:

```json
{
  "id": "rb-relocation_us-explicit-0003",
  "domain": "relocation_us",
  "update_style": "explicit",
  "persona": "Ana",
  "ask_date": "2026-06-01",
  "sessions": [{"id": "...", "date": "2026-01-12", "kind": "background", "turns": [{"role": "user", "content": "..."}]}],
  "probes": [{
    "id": "...", "question": "What time zone am I in now?", "kind": "ripple", "hop": 1,
    "answers": ["Pacific", "PT"], "stale": ["Eastern", "ET"], "expects_unknown": false,
    "evidence": ["Seattle"], "stale_evidence": ["Eastern"], "path": ["home.city", "home.timezone"], "note": "", "options": []
  }]
}
```

## Regenerating

```bash
PYTHONPATH=src python -m butterflybench.generate.build --seed 1234 --out data/butterflybench-v0.3
butterflybench validate data/butterflybench-v0.3
```

The generator is deterministic for a seed and leaves `handwritten.jsonl` alone. World knowledge lives in `src/butterflybench/generate/world.py`.

## Sources of the facts

| Facts | Checked against |
|---|---|
| Time zones of cities and head offices | IANA time zone database (`tests/test_facts.py`, on every push) |
| Currencies, driving sides, languages, which country or state a city is in, head-office countries | Wikidata (`python scripts/check_facts.py`) |
| Which states tax wages | state revenue departments; Washington's income tax starts in 2028 |
| Emergency numbers | national emergency-number pages |
| What a diet leaves out, which meal comes before a shift | common knowledge, kept to cases without real exceptions |

The answer key is right for December 2026. Two cities are used without a time zone question because the name of their time zone is unclear: Dublin (Irish Standard Time is summer time) and Vancouver (British Columbia stays on UTC-7 all year and calls it Pacific time).

`options` lists the choices a forced-choice question names (gold included); it is empty for open questions. The LLM-generated scenarios are written by `scripts/build_handwritten.py`.
