# Contributing

## Results

Ranked results come from this repo's **Benchmark** workflow, so every number has a public log, ran on the same kind of machine and can be repeated. A result from your own computer is useful for checking an adapter, but it isn't ranked.

To get a product ranked or rerun, open an issue with the adapter's name, the product version and any options. A ranked run:

- covers all of `long` with the default 1,000-token memory budget;
- uses the current release of the product;
- for a self-hosted product, uses the benchmark's LLM and host (`MEMORY_MODEL` and `MEMORY_HOST` in `src/butterflybench/relay.py`) and embedding model;
- stays on the board, whatever it scores, until a newer version of the product is run. Repeats are averaged and none is left out.

The leaderboard checks these from what each run recorded, and lists a run that breaks one with the reason.

## Adapters

[docs/ADAPTERS.md](docs/ADAPTERS.md) explains how to write one. An adapter should use a product the way its own documentation recommends:

- Call the product's public API with its default settings. When something else is needed, say why in the adapter's docstring and link the page that recommends it.
- Tune on `dev` and `mini` only. Don't run `test` or `long` to choose a setting.
- Don't add prompts or rules written for ButterflyBench's questions, and don't read a session's `kind` or anything from `probes`.
- Add tests that run without a key or network.

If you work on a product and its adapter uses it wrongly, open an issue or a pull request. A fix that follows the product's documentation is merged and the product is run again.

## Say who you are

If you work for, invest in, advise or are paid by the maker of a memory product, say so in the issue or pull request, including when it's about a competitor's product. It doesn't rule out a change. It's there so others can weigh it.

## The dataset

If you think an answer is wrong or a question has more than one right answer, open an issue with the question's id and, for a fact about the world, a source. A correction gets a new dataset version, and scores are only compared within one version.

Before a pull request:

```bash
ruff check src tests scripts
butterflybench validate
pytest -q
```

Code is under the MIT license and data under CC BY 4.0. By contributing you agree to release your work under the same terms.
