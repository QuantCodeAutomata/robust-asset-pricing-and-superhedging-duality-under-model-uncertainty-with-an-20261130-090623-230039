"""All experiment parameters as module-level variables.

Each variable documents its meaning, unit, and source (a section/equation of
"Robust asset pricing and superhedging duality under model uncertainty with
and without short-sale constraints", or "not specified in the paper" when the
paper leaves the value open).
"""

# ---------------------------------------------------------------------------
# exp_1: single-period no-arbitrage characterization (Section 2)
# ---------------------------------------------------------------------------

EXP1_INTEREST_RATE = 0.02  # deterministic one-period interest rate r, dimensionless; not specified for the general synthetic test, chosen to match the Section 5 annual risk-free rate (Section 5.1)
EXP1_STRICT_POSITIVITY_EPS = 1e-8  # lower bound used to exhibit a "strictly positive" kernel q(omega) > 0 numerically; not specified in the paper (Section 2, Theorems 2.1-2.2)

# Example 2.1 (Section 2.2, p.14-16): two states, two risky securities.
EXAMPLE_2_1_GAINS = {
    "S1": (1.0, -1.0),  # Delta S_1^*(omega_1), Delta S_1^*(omega_2)
    "S2": (-1.0, 2.0),  # Delta S_2^*(omega_1), Delta S_2^*(omega_2)
}
EXAMPLE_2_1_Q1 = (0.25, 0.75)  # Q_1 = (1/4, 3/4), Section 2.2
EXAMPLE_2_1_Q2 = (0.75, 0.25)  # Q_2 = (3/4, 1/4), Section 2.2

# ---------------------------------------------------------------------------
# exp_2: multi-period superhedging duality on a finite event tree (Section 4)
# ---------------------------------------------------------------------------

EXP2_N_PERIODS = 3  # T, number of periods of the synthetic event tree; Theorems 4.2/4.3 are stated for general T, and Section 5's application uses T=2 (p.33), so T=3 is used here to also exercise the general backward-LP algorithm beyond the two-period case (not specified for a separate general-purpose synthetic tree)
EXP2_BRANCHING = 3  # branching factor per node (trinomial), matching the trinomial construction used throughout Section 5 (p.33)
EXP2_N_SECURITIES = 2  # M, number of risky securities in the synthetic tree; not specified for a general-purpose tree beyond Section 5's single-security trinomial application
EXP2_INTEREST_RATE = 0.02  # one-period deterministic interest rate r, matching the Section 5.1 annual 2% benchmark rate
EXP2_RETURN_SPREAD = 0.15  # half-width of the symmetric per-branch gross-return perturbation around 1+r used to build the synthetic tree; not specified in the paper
EXP2_SEED = 20260202  # RNG seed for the synthetic tree and claim construction; not specified in the paper
EXP2_PRIMAL_DUAL_TOLERANCE = 1e-9  # tolerance used to flag a primal/dual gap as numerically non-negligible; the paper reports maximum gaps of order 1e-12/1e-13 (Section 5.2) without stating a formal tolerance

# ---------------------------------------------------------------------------
# exp_3 / exp_4 / exp_5: S&P 500 calibration, pricing, hedging, sensitivity
# (Section 5)
# ---------------------------------------------------------------------------

SP500_TICKER = "SPY"  # Massive has no S&P 500 price-index symbol entitlement for this account; SPY is the ETF tracking the S&P 500 (massive-rest-market-data skill substitution rule)
SP500_START_DATE = "1990-01-01"  # paper: "January 1990 through August 2026" (Section 5.1, p.32)
SP500_END_DATE_PAPER = "2026-08-31"  # paper's stated end of the price series (Section 5.1, p.32)

ANNUAL_RISK_FREE_RATE = 0.02  # baseline annual risk-free rate, Section 5.1, p.32
MONTHLY_RISK_FREE_GROSS_RETURN = ANNUAL_RISK_FREE_RATE  # placeholder; R is computed as (1+rate)**(1/12) in src/calibration.py, Section 5.1

QUANTILE_LOOKBACK_MONTHS = 120  # lookback window for the 5th/50th/95th empirical return quantiles (Section 5.1, p.32)
QUANTILE_LOWER = 0.05  # lower quantile defining the "down" state g_d,t (Section 5.1)
QUANTILE_MEDIAN = 0.50  # median quantile defining the "median" state g_m,t (Section 5.1)
QUANTILE_UPPER = 0.95  # upper quantile defining the "up" state g_u,t (Section 5.1)

CALIBRATION_WINDOWS = (36, 60, 120)  # frequency windows L used to estimate the three martingale kernels q_t^L (Section 5.1, p.33)
BENCHMARK_WINDOW = 60  # the single-model benchmark window (Section 5.1, p.33: "The 60-month kernel is used as the single-model benchmark")
INITIALIZATION_MONTHS = 120  # months reserved for the initial 120-month quantile/frequency calibration before the first valuation date (Section 5.1, p.32)
EVALUATION_HORIZON_MONTHS = 2  # the two-month-ahead option maturity and out-of-sample evaluation horizon (Section 5.1-5.3)

DELTA_BASELINE = 0.04  # baseline probability-bound expansion parameter delta (Section 5.1, p.34: "The baseline analysis uses delta = 0.04")
DELTA_GRID_PAPER = (0.00, 0.02, 0.04, 0.06)  # delta values used in the Section 5.4 sensitivity analysis (Table 3)

VALUATION_DATES_EXPECTED = 317  # number of valuation dates reported by the paper, February 2000 to June 2026 (Section 5.1, p.32)

PRIMAL_DUAL_GAP_TOLERANCE = 1e-6  # tolerance used to flag a primal/dual pricing gap as numerically non-negligible in the real-data calibration; the paper reports maximum gaps of order 1e-12/1e-13 (Section 5.2) without stating a formal tolerance

LP_POSITION_BOUND = 1.0e4  # finite box bound on stock/bond positions used to keep every superhedging LP bounded; not specified in the paper, chosen large relative to the percentage-of-index scale of the problem

# Universe/time-budget note: exp_3, exp_4 and exp_5 operate on a single
# instrument (the S&P 500 index proxy) over the full paper sample period, so
# no universe-size reduction is needed; the only run-time-sensitive axis is
# the 317-date rolling loop, which is always executed at its full paper size.
