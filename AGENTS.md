# AGENTS.md

Guide for coding agents and contributors working in this repository.

## What this repository implements

A replication of selected experiments from "Robust asset pricing and
superhedging duality under model uncertainty with and without short-sale
constraints":

- `exp_1` - single-period no-arbitrage characterization under model
  uncertainty, with and without short-sale constraints (Theorems 2.1-2.4,
  Example 2.1).
- `exp_2` - multi-period superhedging duality on a finite event tree, solved
  by backward linear programming (Theorems 4.2-4.3, Section 4.3).
- `exp_3` - rolling real-data calibration and pricing of synthetic
  two-month at-the-money European puts/calls on two-period trinomial trees
  built from monthly S&P 500 data (Sections 5.1-5.2, Table 1, Figure 3).
- `exp_4` - out-of-sample hedge evaluation of the superhedging strategies of
  `exp_3` along realized S&P 500 paths (Section 5.3, Table 2).
- `exp_5` - sensitivity of the data-supported valuations to the
  probability-bound expansion parameter delta (Section 5.4, Table 3,
  Figure 4).

See `results/RESULTS.md` for the paper comparison and every deviation.

## Layout

- `src/` - flat shared library modules: `lp_tools.py` (linear-program
  primitives: martingale/supermartingale measure search, backward-induction
  node LPs), `single_period.py` (exp_1 markets and theorem checks),
  `event_tree.py` (exp_2 finite event tree and duality check),
  `calibration.py` (exp_3/4/5 trinomial-tree calibration from monthly
  returns: quantile states, Jeffreys-corrected/tilted kernels,
  data-supported family), `pricing.py` (backward-LP pricing of the
  calibrated trees, used by exp_3 and exp_5), `hedging.py` (exp_4 adaptive
  one-period hedge extension), `config.py` (every experiment parameter as a
  module-level, commented constant; no classes or dicts).
- `exp/` - one script per experiment (`exp1.py` ... `exp5.py`), each
  exposing a `run()` function and runnable as `python -m exp.<name>`.
- `data/data_loader.py` - monthly S&P 500 price-index loading through the
  QuantX Dataloader REST API (with a documented Yahoo Finance splice for the
  pre-SPY-inception months; see `results/RESULTS.md`).
- `tests/` - pytest suite: unit tests of `src/` on synthetic/fixture inputs,
  and market-data integration tests (`tests/test_experiments_integration.py`,
  `tests/test_calibration.py`) marked `@pytest.mark.market_data`.
- `results/` - aggregate metrics (`.json`/`.csv`) and static figures
  (`.png`) written by the experiment scripts, plus `results/RESULTS.md`.

## Commands

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY

python -m pytest -m "not market_data"   # unit tests, no network access
python -m pytest -m market_data         # market-data tests (needs API keys)

python -m exp.exp1
python -m exp.exp2
python -m exp.exp3
python -m exp.exp4
python -m exp.exp5

./reproduce.sh   # runs the full sequence above
```

## Conventions

- Every experiment parameter lives in `src/config.py` as an upper-case
  module-level variable with a comment stating its meaning, unit, and source
  (a paper section/equation, or "not specified in the paper"). Do not
  hardcode parameters inside `exp/` or `src/` modules.
- All market data is loaded only through `data/data_loader.py`; no module
  under `src/` or `exp/` calls a data API directly.
- `tests/` contains every pytest file; market-data tests use the
  session-scoped fixture in `tests/conftest.py`, which loads a reduced
  slice and caches it under pytest's cache directory, and are skipped
  automatically when `DATALOADER_API_KEY`/`MASSIVE_API_KEY` are absent.
- API keys are read from the environment via `python-dotenv` and kept only
  in an uncommitted `.env` file (see `.env.example` for the placeholders).
- No raw or market-derived time series, and no `.html` plots, are ever
  committed; `results/` holds only aggregate summary tables and static
  `.png`/`.pdf` figures.
- Re-running an experiment script overwrites its files in `results/`. The
  narrative numbers and verdicts in `results/RESULTS.md` are not regenerated
  automatically: after a rerun, check them against the new files in
  `results/` and update `results/RESULTS.md` by hand.
