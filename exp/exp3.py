"""exp_3: Rolling real-data calibration and pricing of synthetic European
options on trinomial trees (paper Section 5.1-5.2).

At each of 317 monthly valuation dates (February 2000 to June 2026), a
two-period trinomial tree is calibrated from the preceding monthly S&P 500
price-index returns (``src/calibration.py``) and a synthetic two-month
at-the-money European put and call are priced (``src/pricing.py``) under:
the single-model (60-month kernel) benchmark, the data-supported martingale
lower/upper values over N_t(A), the data-supported supermartingale upper
value over S_t(A), the unrestricted (Theorem 4.2) and no-short (Theorem 4.3)
superhedging prices, and a complete-dual cross-check of the superhedging
duality (Section 4, applied to the two-period tree as in Section 5.2).

Run as ``python -m exp.exp3``. Writes results/exp3_table1_summary.csv,
results/exp3_primal_dual_gap.json and results/exp3_figure3_prices.png.
"""
from __future__ import annotations

import json
import time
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
    DELTA_BASELINE,
    LP_POSITION_BOUND,
    PRIMAL_DUAL_GAP_TOLERANCE,
    QUANTILE_LOOKBACK_MONTHS,
    SP500_END_DATE_PAPER,
    SP500_START_DATE,
    SP500_TICKER,
    VALUATION_DATES_EXPECTED,
)
from src.pricing import price_date

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
TABLE1_PATH = RESULTS_DIR / "exp3_table1_summary.csv"
GAP_PATH = RESULTS_DIR / "exp3_primal_dual_gap.json"
FIGURE3_PATH = RESULTS_DIR / "exp3_figure3_prices.png"
LOADER_META_PATH = RESULTS_DIR / "exp3_data_loader_meta.json"


def _summary_stats(values: pd.Series) -> dict:
    return {
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std(ddof=1)),
        "p5": float(values.quantile(0.05)),
        "p95": float(values.quantile(0.95)),
    }


def run(full: bool = True) -> dict:
    """Run the Section 5.1-5.2 rolling calibration and pricing.

    ``full`` selects the paper's sample period (January 1990 - August 2026);
    there is no reduced mode, since a single instrument processed with
    closed-form LPs over 317 dates runs in well under a minute.
    """
    t0 = time.time()
    series, meta = load_sp500_monthly(SP500_START_DATE, SP500_END_DATE_PAPER, ticker=SP500_TICKER)
    R = ANNUAL_RISK_FREE_RATE  # overwritten below by the monthly conversion, kept for clarity
    R = (1.0 + ANNUAL_RISK_FREE_RATE) ** (1.0 / 12.0)

    calibrations = calibrate_all(series, R, windows=CALIBRATION_WINDOWS, quantile_lookback=QUANTILE_LOOKBACK_MONTHS)
    load_elapsed = time.time() - t0

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    loader_meta = {
        "n_months_loaded": int(len(series)),
        "date_range": [series.index.min().strftime("%Y-%m-%d"), series.index.max().strftime("%Y-%m-%d")],
        "n_valuation_dates": len(calibrations),
        "ticker_details": meta.get("ticker_details"),
        "non_massive_source": meta.get("non_massive_source"),
        "pre_inception_splice": meta.get("pre_inception_splice"),
        "load_and_calibration_seconds": load_elapsed,
    }
    with open(LOADER_META_PATH, "w") as f:
        json.dump(loader_meta, f, indent=2, default=str)

    assert len(calibrations) == VALUATION_DATES_EXPECTED, (
        f"expected {VALUATION_DATES_EXPECTED} valuation dates (Section 5.1, p.32), got {len(calibrations)}"
    )

    rows = []
    max_gap_unrestricted = 0.0
    max_gap_no_short = 0.0
    t1 = time.time()
    for option_type in ("put", "call"):
        for cal in calibrations:
            res = price_date(cal, option_type, DELTA_BASELINE, LP_POSITION_BOUND)
            gap_u = abs(res.superhedging_unrestricted - res.complete_dual_unrestricted)
            gap_c = abs(res.superhedging_no_short - res.complete_dual_no_short)
            max_gap_unrestricted = max(max_gap_unrestricted, gap_u)
            max_gap_no_short = max(max_gap_no_short, gap_c)
            rows.append({
                "option_type": option_type,
                "date": res.date,
                "S_t": res.S_t,
                "single_model_benchmark": res.single_model,
                "data_supported_martingale_lower": res.martingale_lower,
                "data_supported_martingale_upper": res.martingale_upper,
                "data_supported_supermartingale_upper": res.supermartingale_upper,
                "superhedging_unrestricted": res.superhedging_unrestricted,
                "superhedging_no_short": res.superhedging_no_short,
                "complete_dual_unrestricted": res.complete_dual_unrestricted,
                "complete_dual_no_short": res.complete_dual_no_short,
                "primal_dual_gap_unrestricted": gap_u,
                "primal_dual_gap_no_short": gap_c,
            })
    pricing_elapsed = time.time() - t1

    df = pd.DataFrame(rows)

    # Table 1: cross-sectional summary statistics across the 317 valuation
    # dates for each pricing quantity, in percent of the contemporaneous
    # index level (Section 5.1-5.2, Table 1). This is a model-comparison
    # table (rows = pricing quantity), not a date-indexed series.
    quantities = [
        "single_model_benchmark",
        "data_supported_martingale_lower",
        "data_supported_martingale_upper",
        "data_supported_supermartingale_upper",
        "superhedging_unrestricted",
        "superhedging_no_short",
    ]
    table1_rows = []
    for option_type in ("put", "call"):
        sub = df[df["option_type"] == option_type]
        for q in quantities:
            stats = _summary_stats(sub[q])
            table1_rows.append({"option_type": option_type, "quantity": q, **stats})
    table1 = pd.DataFrame(table1_rows)
    table1.to_csv(TABLE1_PATH, index=False)

    gap_report = {
        "n_valuation_dates": len(calibrations),
        "max_abs_primal_dual_gap_unrestricted": max_gap_unrestricted,
        "max_abs_primal_dual_gap_no_short": max_gap_no_short,
        "tolerance": PRIMAL_DUAL_GAP_TOLERANCE,
        "load_and_calibration_seconds": load_elapsed,
        "pricing_seconds": pricing_elapsed,
    }
    with open(GAP_PATH, "w") as f:
        json.dump(gap_report, f, indent=2)

    assert max_gap_unrestricted < PRIMAL_DUAL_GAP_TOLERANCE, (
        f"unrestricted primal/complete-dual gap {max_gap_unrestricted} exceeds tolerance (Theorem 4.2, Section 5.2)"
    )
    assert max_gap_no_short < PRIMAL_DUAL_GAP_TOLERANCE, (
        f"no-short primal/complete-dual gap {max_gap_no_short} exceeds tolerance (Theorem 4.3, Section 5.2)"
    )

    # Figure 3 analogue: time series of the put pricing quantities (percent
    # of the contemporaneous index level) across the 317 valuation dates.
    put = df[df["option_type"] == "put"].sort_values("date")
    fig, ax = plt.subplots(figsize=(10, 5))
    for q, label in [
        ("single_model_benchmark", "Single-model benchmark (60-month)"),
        ("data_supported_martingale_upper", "Data-supported martingale upper"),
        ("data_supported_supermartingale_upper", "Data-supported supermartingale upper"),
        ("superhedging_unrestricted", "Superhedging, unrestricted (Thm 4.2)"),
        ("superhedging_no_short", "Superhedging, no short sales (Thm 4.3)"),
    ]:
        ax.plot(put["date"], put[q], label=label, linewidth=1.0)
    ax.set_title("Synthetic two-month ATM put valuations, S&P 500, Feb 2000 - Jun 2026")
    ax.set_xlabel("Valuation date")
    ax.set_ylabel("Price (% of spot)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURE3_PATH, dpi=150)
    plt.close(fig)

    return {
        "table1_path": str(TABLE1_PATH),
        "gap_report": gap_report,
        "table1": table1.to_dict(orient="records"),
    }


if __name__ == "__main__":
    result = run()
    print(json.dumps(result["gap_report"], indent=2))
    print(f"Saved -> {result['table1_path']}")
    print(f"Saved -> {FIGURE3_PATH}")
