# RippleBench data, v0.1

License: CC BY 4.0. All people and conversations are fictional. Company names in `job_change` are real because the ripple questions depend on public facts about them.

## Files

| File | Scenarios | Use |
|---|---|---|
| `mini.jsonl` | 24 | one per domain × update style, taken from dev; for quick, cheap runs |
| `dev.jsonl` | 54 | tuning and debugging |
| `test.jsonl` | 306 | reported results |
| `handwritten.jsonl` | 12 | messier, hand-written conversations; report separately |

`ripplebench run --split all` loads dev, test and handwritten (not mini, which is inside dev).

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
PYTHONPATH=src python -m ripplebench.generate.build --seed 1234 --out data/ripplebench-v0.1
ripplebench validate data/ripplebench-v0.1
```

The generator is deterministic for a seed and leaves `handwritten.jsonl` alone. World knowledge lives in `src/ripplebench/generate/world.py`.

`options` lists the choices a forced-choice question names (gold included); it is empty for open questions. The hand-written scenarios are written by `scripts/build_handwritten.py`.
