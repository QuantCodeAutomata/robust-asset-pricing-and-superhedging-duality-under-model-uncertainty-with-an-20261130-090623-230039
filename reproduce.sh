#!/usr/bin/env bash
# Runs the test suite and every experiment of the replication, in order.
set -uo pipefail

cd "$(dirname "$0")"

echo "== Unit tests (no market data) =="
python -m pytest -m "not market_data" || exit 1

echo "== exp_1: single-period no-arbitrage characterization (Section 2) =="
python -m exp.exp1

echo "== exp_2: multi-period superhedging duality on a finite event tree (Section 4) =="
python -m exp.exp2

echo "== exp_3: rolling S&P 500 calibration and option pricing (Section 5.1-5.2) =="
python -m exp.exp3

echo "== exp_4: out-of-sample hedge evaluation (Section 5.3) =="
python -m exp.exp4

echo "== exp_5: sensitivity to the probability-bound parameter delta (Section 5.4) =="
python -m exp.exp5

echo "== Market-data tests =="
python -m pytest -m market_data

echo "Done. See results/RESULTS.md for the comparison against the paper."
