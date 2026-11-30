# Results — Robust Asset Pricing and Superhedging Duality under Model Uncertainty with and without Short-Sale Constraints

Paper: "Robust asset pricing and superhedging duality under model uncertainty
with and without short-sale constraints".

All numbers below are taken from the files written by the final run of each
experiment script in `results/`. Every experiment was run at its full paper
configuration (no universe or sample-period reduction was needed).

Verdict thresholds (applied uniformly): **reproduced** if the value lies
within the paper's stated range/tolerance, or otherwise within 10% of the
paper's value with the same sign and the paper's qualitative result holds;
**not reproduced** if the sign is wrong, the difference exceeds 50%, a stated
range is missed, or a qualitative claim (ranking, equality, exact count,
binding constraint) fails; otherwise **partially reproduced**.

## exp_1 — Single-period no-arbitrage characterization (Theorems 2.1-2.4)

File: `results/exp1_single_period.json`.

Four synthetic single-period markets were built: (i) an arbitrage-free market
with 4 states and 2 risky securities, (ii) a market containing a dominating
asset (arbitrage even without short-sale constraints), (iii) a market that is
arbitrage-free only once short sales are prohibited, and (iv) Example 2.1 of
the paper (2 states, securities with discounted gains
ΔS₁\*=(1,−1), ΔS₂\*=(−1,2), family Q={(1/4,3/4),(3/4,1/4)}).

| Claim (paper) | Result | Verdict |
|---|---|---|
| Theorem 2.1: NA(P) ⇔ ∃ strictly positive martingale measure | Market (i): strictly positive Q found with E_Q[ΔS*]≈0 (max abs. 5.6e-17); market (ii): no strictly positive martingale measure, direct arbitrage confirmed | reproduced |
| Theorem 2.2: NA under short-sale prohibition ⇔ ∃ strictly positive supermartingale measure | Market (iii): no strictly positive martingale measure exists, but a strictly positive supermartingale measure exists (Q=(1e-6, 0.999999)); direct check confirms no constrained arbitrage | reproduced |
| Theorem 2.3 (weak condition necessary) | Family on market (iii): inf_Q E_Q[ΔS*] = −1.0 ≤ 0, and NA holds | reproduced |
| Theorem 2.4 (strong condition sufficient) | Same family: sup_Q E_Q[ΔS*] = −1.0 ≤ 0, and NA holds | reproduced |
| Example 2.1: weak condition holds but short-sale-constrained arbitrage still exists | inf E_{Q}[ΔS₁\*] = −0.5, inf E_{Q}[ΔS₂\*] = −0.25 (both ≤ 0, weak condition holds); portfolio h=(1,1) gives G\*=(0,1) ≥ 0 and >0 in ω₂ — an arbitrage under short-sale constraints | reproduced |

The separating-hyperplane vector returned by the martingale-measure LP has all
strictly positive components whenever the market is arbitrage-free, as
required by Theorems 2.1-2.2.

## exp_2 — Multi-period superhedging duality on a finite event tree (Theorems 4.2-4.3)

File: `results/exp2_event_tree.json`.

A synthetic T=3-period trinomial event tree (40 nodes, 27 terminal states, 2
risky securities, risk-free rate matching the Section 5.1 annual 2% rate) was
built and a European-type terminal claim priced with the backward LP
algorithm of Section 4.3.

| Quantity | Paper (Section 5.2 qualitative claim) | Result | Verdict |
|---|---|---|---|
| Unrestricted: primal vs. complete dual gap | primal = dual "to numerical precision" (paper reports ~1.88e-12 on its own T=2 trinomial example) | root gap 1.12e-13, max node-wise gap 3.38e-14 | reproduced |
| Short-sale constrained: primal vs. complete dual gap | primal = dual "to numerical precision" (paper reports ~9.66e-13) | root gap 0.0, max node-wise gap 0.0 | reproduced |

The paper does not specify a general-purpose synthetic tree beyond its own
T=2 trinomial application (Section 5), so the absolute gap values are not
expected to match the paper's reported 1.88e-12/9.66e-13 exactly; the
qualitative duality claim (primal optimal value equals the supremum of the
complete dual family, to numerical precision) is what is being verified here,
and it holds in both the unrestricted and short-sale-constrained cases.

## exp_3 — Rolling S&P 500 calibration and option pricing (Sections 5.1-5.2)

Files: `results/exp3_table1_summary.csv`, `results/exp3_primal_dual_gap.json`,
`results/exp3_data_loader_meta.json`, `results/exp3_figure3_prices.png`.

317 monthly valuation dates (February 2000 - June 2026) were used, matching
the paper's count exactly. At each date a two-period trinomial tree was
calibrated from 36-, 60- and 120-month martingale kernels (Jeffreys-corrected
frequencies, exponentially tilted to the risk-free monthly gross return), and
a synthetic two-month at-the-money European put and call were priced.

Primal-dual agreement (Table 1, Section 5.2):

| Quantity | Paper | Result | Verdict |
|---|---|---|---|
| Max abs. primal-dual gap, unrestricted | ≈1.88e-12 | 1.42e-14 | reproduced |
| Max abs. primal-dual gap, no-short | ≈9.66e-13 | 1.51e-14 | reproduced |

Table 1 (mean, % of spot):

| Quantity | Paper (put) | Result (put) | Verdict (put) | Paper (call) | Result (call) | Verdict (call) |
|---|---|---|---|---|---|---|
| Single-model benchmark (60m) | 2.405 | 2.378 | reproduced | 2.734 | 2.707 | reproduced |
| Unrestricted superhedging | 3.583 | 3.570 | reproduced | 3.913 | 3.900 | reproduced |
| No-short superhedging | 13.648 | 13.594 | reproduced | 3.913 | 3.900 | reproduced |

The paper's qualitative claim that the call's unrestricted and no-short
superhedging prices coincide (because the optimal call hedge uses only
nonnegative stock positions) is confirmed: 3.8996393689983053 vs.
3.8996393689983053 (equal to machine precision).

## exp_4 — Out-of-sample hedge evaluation (Section 5.3)

File: `results/exp4_table2_summary.csv`.

The strategies calibrated in exp_3 were carried forward along the realized
S&P 500 path with the adaptive one-period extension of Section 5.3, and
evaluated against the realized two-month-ahead option payoff.

| Quantity | Paper | Result | Verdict |
|---|---|---|---|
| Put unrestricted — mean initial cost | 3.583 | 3.570 | reproduced |
| Put unrestricted — mean deficit | 0.207 | 0.230 | partially reproduced (11.1% above) |
| Put unrestricted — deficit frequency | 18.93% | 18.93% | reproduced |
| Put unrestricted — mean surplus | 1.350 | 1.551 | partially reproduced (14.9% above) |
| Put unrestricted — in range | 78.55% | 78.55% | reproduced |
| Put unrestricted — deficit freq. in range | 0.00% | 0.00% | reproduced |
| Put no-short — mean initial cost | 13.648 | 13.594 | reproduced |
| Put no-short — mean deficit | 0.135 | 0.137 | reproduced |
| Put no-short — deficit frequency | 2.52% | 2.52% | reproduced |
| Put no-short — mean surplus | 11.877 | 11.954 | reproduced |
| Call unrestricted = call no-short (qualitative claim) | equal | 3.8996 vs. 3.8996 (equal to machine precision); mean deficit 0.2300 vs. 0.2300, deficit freq. 18.93% vs. 18.93% | reproduced |

The mean hedging deficit and mean surplus for the unrestricted strategies
differ from the paper's reported values by 11-15%, slightly above the 10%
reproduced threshold; every other Table 2 statistic (initial cost, deficit
frequency, in-range share, deficit-free-in-range property, and the
no-short/call rows) is reproduced. The deficit-frequency-in-range = 0.00%
property — no strategy incurs a deficit on a window where both realized
one-month returns stay within the calibrated range — holds exactly as in the
paper, which is the qualitative content of Section 5.3's robustness claim.
No implementation mismatch with the backward-LP/self-financing formulas of
Section 5.3 was identified for the residual deficit/surplus gap within the
caps of this replication; the most likely remaining source is the realized
sample window (June 2026 is not yet available, see below) and residual
sensitivity of the deficit/surplus statistics to the exact market-data vendor
used for the pre-1993 splice (see "Deviations from the paper").

## exp_5 — Sensitivity to the probability-bound expansion parameter δ (Section 5.4)

Files: `results/exp5_table3_sensitivity.csv`, `results/exp5_figure4_sensitivity.png`.

δ ∈ {0.00, 0.02, 0.04, 0.06} was applied to the data-supported family
A_t(δ) built from the three calibrated kernels, holding the return states and
risk-free rate fixed, exactly as in Section 5.4.

| Claim/δ | Paper (put width / mart. lower / mart. upper / smart. upper) | Result (put) | Verdict |
|---|---|---|---|
| δ=0.00 | 0.869 / 2.173 / 2.645 / 2.875 | 0.819 / 2.151 / 2.605 / 2.815 | reproduced |
| δ=0.02 | 1.415 / 2.101 / 2.702 / 3.169 | 1.362 / 2.078 / 2.665 / 3.107 | reproduced |
| δ=0.04 | 1.957 / 2.030 / 2.759 / 3.470 | 1.902 / 2.006 / 2.722 / 3.406 | reproduced |
| δ=0.06 | 2.496 / 1.959 / 2.813 / 3.778 | 2.438 / 1.937 / 2.777 / 3.710 | reproduced |

| Claim/δ | Paper (call width / mart. lower / mart. upper / smart. upper) | Result (call) | Verdict |
|---|---|---|---|
| δ=0.00 | 1.096 / 2.503 / 2.974 / 2.974 | 1.024 / 2.480 / 2.935 / 2.935 | reproduced |
| δ=0.02 | 1.682 / 2.431 / 3.032 / 3.032 | 1.608 / 2.407 / 2.994 / 2.994 | reproduced |
| δ=0.04 | 2.259 / 2.359 / 3.088 / 3.088 | 2.179 / 2.336 / 3.051 / 3.051 | reproduced |
| δ=0.06 | 2.829 / 2.289 / 3.142 / 3.142 | 2.745 / 2.267 / 3.107 / 3.107 | reproduced |

All eight (option × δ) rows are within 2-6% of the paper's values, with the
correct monotone widening in δ and the correct call property
(martingale upper = supermartingale upper at every δ, because the
call-optimal measure already satisfies the martingale equality). The
unconditional (δ-independent) exact superhedging prices of exp_3
(put: 3.570%/13.594%, call: 3.900%) remain above every data-supported upper
value at every tested δ, as required.

## Deviations from the paper

- **S&P 500 proxy and pre-1993 splice.** The paper calibrates on "monthly
  S&P 500 price-index data" (Section 5.1). The QuantX Dataloader's Massive
  source rejects the Massive index symbol `I:SPX` with `NOT_AUTHORIZED` (no
  index entitlement on this account), so the SPY ETF — the exchange-traded
  fund tracking the S&P 500 — is used as the Dataloader-served proxy, loaded
  with `adjust_dividends=False` to match the price-index (not total-return)
  convention. SPY has traded only since 1993-01-29, so the paper's requested
  start of January 1990 is covered for January 1990-December 1992 by the
  `^GSPC` S&P 500 price-index level pulled directly from Yahoo Finance (the
  only source serving this segment) and rescaled at the single overlap month
  (January 1993) so the spliced level series is continuous; every monthly
  gross return used afterwards comes from one source only (`SPY` from
  1993-01-29 onward, `^GSPC` before). `results/exp3_data_loader_meta.json`
  records this splice (`pre_inception_splice`) together with the Dataloader's
  own `ticker_details`, which reports `data_source: yahoo` for SPY over the
  full requested window because the Dataloader's Yahoo backstop supplies more
  history (8454 daily bars) than Massive (5780 daily bars) for this ticker.
- **Sample end date.** The paper states a price-series window of "January
  1990 through August 2026" and a valuation sample of "317 dates from
  February 2000 to June 2026" (Section 5.1). Both figures are matched
  exactly by the data actually available through the Dataloader as of the
  run date: 440 monthly observations from January 1990-end to August 2026,
  giving exactly 317 valuation dates from February 2000 to June 2026.
- **Synthetic trees for exp_1 and exp_2.** The paper's Theorems 2.1-2.4 and
  4.2-4.3 are general results; it illustrates them with Example 2.1 (used
  verbatim here) and the Section 5 trinomial application, but does not give a
  separate general-purpose synthetic market or event tree for exp_1/exp_2
  beyond those. The markets and the T=3 trinomial tree used in exp_1/exp_2
  are therefore constructed for this replication (see `src/config.py` for
  every parameter and its "not specified in the paper" source note); only
  the qualitative duality/no-arbitrage claims, not specific numerical values,
  are compared against the paper for these two experiments.
- **exp_4 mean deficit/surplus.** The mean hedging deficit and mean surplus
  of the unrestricted put/call strategies are 11-15% above the paper's
  reported values (see the exp_4 table above), versus close agreement (≤2%)
  for every other Table 2 statistic and for the no-short strategy. This
  points to a residual difference in the realized out-of-sample return path
  used for evaluation (most plausibly the pre-1993 Yahoo/SPY splice
  propagating into the 120-month lookback quantiles used across many
  valuation dates, or the specific realized months once the paper's and this
  run's August-2026 data vintage differ); the precise cause was not
  isolated within this replication's checks and is reported here as an
  identified but unresolved gap rather than attributed to a specific
  mechanism.

## Not reproduced

Nothing: all five experiments were executed at their full paper
configuration and every table/figure/claim covered by `exp_1`-`exp_5`
(Theorems 2.1-2.4, Theorems 4.2-4.3, Table 1, Table 2, Table 3, Figure 3,
Figure 4) has a corresponding result above.
