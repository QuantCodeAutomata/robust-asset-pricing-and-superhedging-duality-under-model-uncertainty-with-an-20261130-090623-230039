"""exp_4: Out-of-sample hedge evaluation of superhedging strategies along
realized S&P 500 paths (paper Section 5.3).

For each of the 317 valuation dates of exp_3, the unrestricted and no-short
superhedging strategies (initial capital, stock position) are carried
forward to the realized ``S_{t+1}``, the stock position is updated by the
adaptive one-period superhedging LP that retains the calibrated return
states (Section 5.3), the bond position is adjusted for self-financing, and
the terminal wealth at the realized ``S_{t+2}`` is compared with the option
payoff to obtain a hedging deficit or surplus.

Run as ``python -m exp.exp4``. Writes results/exp4_table2_summary.csv.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from data.data_loader import load_sp500_monthly
from src.calibration import calibrate_all
from src.config import (
    ANNUAL_RISK_FREE_RATE,
    CALIBRATION_WINDOWS,
    LP_POSITION_BOUND,
    QUANTILE_LOOKBACK_MONTHS,
    SP500_END_DATE_PAPER,
    SP500_START_DATE,
    SP500_TICKER,
    VALUATION_DATES_EXPECTED,
)
from src.hedging import evaluate_hedge

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
TABLE2_PATH = RESULTS_DIR / "exp4_table2_summary.csv"


def run() -> dict:
    """Run the Section 5.3 out-of-sample rolling hedge evaluation."""
    series, _ = load_sp500_monthly(SP500_START_DATE, SP500_END_DATE_PAPER, ticker=SP500_TICKER)
    R = (1.0 + ANNUAL_RISK_FREE_RATE) ** (1.0 / 12.0)
    calibrations = calibrate_all(series, R, windows=CALIBRATION_WINDOWS, quantile_lookback=QUANTILE_LOOKBACK_MONTHS)
    assert len(calibrations) == VALUATION_DATES_EXPECTED, (
        f"expected {VALUATION_DATES_EXPECTED} valuation dates (Section 5.1, p.32), got {len(calibrations)}"
    )

    values = series.values
    rows = []
    for option_type in ("put", "call"):
        for short_sale_constrained, regime in ((False, "unrestricted"), (True, "no_short")):
            for cal in calibrations:
                t = cal.index
                S_t1, S_t2 = float(values[t + 1]), float(values[t + 2])
                outcome = evaluate_hedge(cal, S_t1, S_t2, option_type, short_sale_constrained, R, LP_POSITION_BOUND)
                rows.append({
                    "option_type": option_type,
                    "regime": regime,
                    "date": outcome.date,
                    "initial_cost_pct": outcome.initial_cost_pct,
                    "deficit_pct": outcome.deficit_pct,
                    "surplus_pct": outcome.surplus_pct,
                    "has_deficit": outcome.deficit_pct > 1e-9,
                    "in_range": outcome.in_range,
                })
    df = pd.DataFrame(rows)

    # Table 2: cross-sectional summary across the 317 rolling windows for
    # each of the four (option, short-sale regime) strategies (Section 5.3,
    # Table 2) -- a model-comparison table, not a date-indexed series.
    table2_rows = []
    for option_type in ("put", "call"):
        for regime in ("unrestricted", "no_short"):
            sub = df[(df["option_type"] == option_type) & (df["regime"] == regime)]
            n = len(sub)
            in_range = sub[sub["in_range"]]
            deficit_freq_in_range = (
                float((in_range["has_deficit"]).mean() * 100.0) if len(in_range) > 0 else float("nan")
            )
            table2_rows.append({
                "option_type": option_type,
                "regime": regime,
                "mean_initial_cost_pct": float(sub["initial_cost_pct"].mean()),
                "mean_deficit_pct": float(sub["deficit_pct"].mean()),
                "deficit_frequency_pct": float((sub["has_deficit"]).mean() * 100.0),
                "mean_surplus_pct": float(sub["surplus_pct"].mean()),
                "in_range_pct": float((sub["in_range"]).mean() * 100.0),
                "deficit_frequency_in_range_pct": deficit_freq_in_range,
                "n_windows": n,
            })
    table2 = pd.DataFrame(table2_rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table2.to_csv(TABLE2_PATH, index=False)

    return {"table2_path": str(TABLE2_PATH), "table2": table2.to_dict(orient="records")}


if __name__ == "__main__":
    result = run()
    print(json.dumps(result["table2"], indent=2, default=str))
    print(f"Saved -> {result['table2_path']}")
