# RippleBench data, v0.2

License: CC BY 4.0. All people and conversations are fictional. Company names in `job_change` are real because the ripple questions depend on public facts about them.

## Files

| File | Scenarios | Use |
|---|---|---|
| `mini.jsonl` | 24 | one per domain × update style, taken from dev; for quick, cheap runs |
| `dev.jsonl` | 54 | tuning and debugging |
| `test.jsonl` | 306 | held-out scenarios; the source of `long` |
| `handwritten.jsonl` | 12 | messier, hand-written conversations; report separately |
| `long.jsonl` | 72 | ranked results: three test scenarios per domain × update style (id + `-long`), each buried in 30-40 extra filler sessions, at least 10 of them after the last update; same questions |

On `long`, `ripplebench run` caps the memory the reader sees at 1,000 tokens (`--context-budget`, chars / 4). Every long conversation is more than twice that, so full-context reports "can't run"; other systems' retrieved memory is cut at a line boundary when it is over the budget (`truncated` in each record). `--context-budget 0` lifts the cap, which lets full-context run as a ceiling.

`ripplebench run --split all` loads dev, test and handwritten (not mini, which is inside dev, and not long, which repeats test's probes).

In `long.jsonl` every original session keeps its id, date and place in the order; the added filler sessions have ids ending `-fNN` and are drawn without repeats from `FILLERS` and `LONG_FILLERS` in `src/ripplebench/generate/templates.py`, skipping any that mention a probe alias or a name from `world.py`, or whose topic would be a second answer to a stable question (`COMPETING_FILLER`). `ask_date` moves later only when added sessions run past it. The validator checks each long scenario against its test original.

## Format

One scenario per line. Fields are defined in `src/ripplebench/schema.py`:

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
PYTHONPATH=src python -m ripplebench.generate.build --seed 1234 --out data/ripplebench-v0.2
ripplebench validate data/ripplebench-v0.2
```

The generator is deterministic for a seed and leaves `handwritten.jsonl` alone. World knowledge lives in `src/ripplebench/generate/world.py`.

`options` lists the choices a forced-choice question names (gold included); it is empty for open questions. The hand-written scenarios are written by `scripts/build_handwritten.py`.
