"""exp_5: Sensitivity of data-supported valuations to the probability-bound
expansion parameter delta (paper Section 5.4).

At each of the 317 valuation dates of exp_3, the calibrated return states,
the three martingale kernels, and the risk-free rate are held fixed while
delta is varied over {0.00, 0.02, 0.04, 0.06}. For both the put and the
call, the valuation width over A_t(delta), the martingale lower/upper
values over N_t(A), and the supermartingale upper value over S_t(A) are
computed and averaged (as percentages of the contemporaneous index level)
across all valuation dates (Table 3, Figure 4).

Run as ``python -m exp.exp5``. Writes results/exp5_table3_sensitivity.csv
and results/exp5_figure4_sensitivity.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from data.data_loader import load_sp500_monthly
from src.calibration import calibrate_all
from src.config import (
    ANNUAL_RISK_FREE_RATE,
    CALIBRATION_WINDOWS,
    DELTA_GRID_PAPER,
    LP_POSITION_BOUND,
    QUANTILE_LOOKBACK_MONTHS,
    SP500_END_DATE_PAPER,
    SP500_START_DATE,
    SP500_TICKER,
    VALUATION_DATES_EXPECTED,
)
from src.pricing import price_date

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
TABLE3_PATH = RESULTS_DIR / "exp5_table3_sensitivity.csv"
FIGURE4_PATH = RESULTS_DIR / "exp5_figure4_sensitivity.png"


def run() -> dict:
    """Run the Section 5.4 delta-sensitivity analysis."""
    series, _ = load_sp500_monthly(SP500_START_DATE, SP500_END_DATE_PAPER, ticker=SP500_TICKER)
    R = (1.0 + ANNUAL_RISK_FREE_RATE) ** (1.0 / 12.0)
    calibrations = calibrate_all(series, R, windows=CALIBRATION_WINDOWS, quantile_lookback=QUANTILE_LOOKBACK_MONTHS)
    assert len(calibrations) == VALUATION_DATES_EXPECTED, (
        f"expected {VALUATION_DATES_EXPECTED} valuation dates (Section 5.1, p.32), got {len(calibrations)}"
    )

    rows = []
    for option_type in ("put", "call"):
        for delta in DELTA_GRID_PAPER:
            widths, mart_lower, mart_upper, smart_upper = [], [], [], []
            for cal in calibrations:
                res = price_date(cal, option_type, delta, LP_POSITION_BOUND)
                widths.append(res.width_upper - res.width_lower)
                mart_lower.append(res.martingale_lower)
                mart_upper.append(res.martingale_upper)
                smart_upper.append(res.supermartingale_upper)
            rows.append({
                "option_type": option_type,
                "delta": delta,
                "valuation_width_pct": sum(widths) / len(widths),
                "martingale_lower_pct": sum(mart_lower) / len(mart_lower),
                "martingale_upper_pct": sum(mart_upper) / len(mart_upper),
                "supermartingale_upper_pct": sum(smart_upper) / len(smart_upper),
            })
    table3 = pd.DataFrame(rows)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    table3.to_csv(TABLE3_PATH, index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    for ax, option_type in zip(axes, ("put", "call")):
        sub = table3[table3["option_type"] == option_type]
        ax.plot(sub["delta"], sub["martingale_upper_pct"], marker="o", label="Martingale upper")
        ax.plot(sub["delta"], sub["supermartingale_upper_pct"], marker="s", label="Supermartingale upper")
        ax.set_title(f"{option_type.capitalize()} option")
        ax.set_xlabel("delta")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Value (% of index level)")
    axes[0].legend()
    fig.suptitle("Data-supported upper valuations vs. probability-bound expansion delta (Section 5.4)")
    fig.tight_layout()
    fig.savefig(FIGURE4_PATH, dpi=150)
    plt.close(fig)

    return {"table3_path": str(TABLE3_PATH), "figure4_path": str(FIGURE4_PATH), "table3": table3.to_dict(orient="records")}


if __name__ == "__main__":
    result = run()
    print(json.dumps(result["table3"], indent=2, default=str))
    print(f"Saved -> {result['table3_path']}")
    print(f"Saved -> {result['figure4_path']}")
