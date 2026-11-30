# Robust Asset Pricing and Superhedging Duality under Model Uncertainty, with and without Short-Sale Constraints

Replication of five experiments from "Robust asset pricing and superhedging
duality under model uncertainty with and without short-sale constraints".

The five experiments (single-period no-arbitrage characterization,
multi-period superhedging duality, rolling S&P 500 calibration and pricing,
out-of-sample hedge evaluation, and the delta-sensitivity analysis) have been
run at their full paper configuration. See `results/RESULTS.md` for the
comparison against the paper's reported values.

## Layout

- `src/` - shared library modules (markets, event trees, LP primitives,
  calibration, pricing, hedging).
- `exp/` - one script per experiment, run as `python -m exp.<name>`.
- `data/` - market-data loading code (`data/data_loader.py`).
- `tests/` - pytest test suite.
- `results/` - aggregate metrics and static figures produced by the
  experiments, plus `results/RESULTS.md`.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # fill in DATALOADER_API_KEY and MASSIVE_API_KEY
```

## Tests

```bash
python -m pytest -m "not market_data"
```

## Experiments

```bash
python -m exp.exp1   # single-period no-arbitrage characterization (Section 2)
python -m exp.exp2   # multi-period superhedging duality on a finite event tree (Section 4)
python -m exp.exp3   # rolling S&P 500 calibration and option pricing (Section 5.1-5.2)
python -m exp.exp4   # out-of-sample hedge evaluation (Section 5.3)
python -m exp.exp5   # sensitivity to the probability-bound parameter delta (Section 5.4)
```
