# Strategy Engineering Journal

This is a concise index of the strategy-development observations recorded in
[`docs/trade_journal.md`](../trade_journal.md). Those entries are the source of
the reported figures below. They do not include complete datasets, model
artifacts, or benchmark protocols, so treat them as development notes rather
than independently reproducible conclusions.

## 28 August–1 September 2026 — portfolio risk

The journal records positive aggregate R across BTC, ETH, and SOL in a
1,493-trade observation, while identifying drawdown and risk-adjusted return as
important constraints. It describes diversification and execution sizing as
questions to test, not as guaranteed fixes.

## 9–13 September 2026 — regime detection

The notes report positive research expectancy alongside substantial drawdown
and a concern about possible edge decay. OOD/MoE was explored as a way to
recognize market states, but the result was explicitly described as
unproven.

## 25 September–14 October 2026 — OOD/MoE evaluation

The notes say that high geometric or temporal similarity did not by itself
identify profitable regimes in a naive strategy experiment. The proposed
follow-up was to make primitive features economically relevant and evaluate
them with purged walk-forward and Monte Carlo procedures. This is a useful
warning against treating regime classification accuracy as trading edge.

## 10–18 October 2026 — data quality, parity, and efficiency

The journal records improved research/live similarity after using higher
quality data and revisiting bid/ask depth features. It reports an increase in
average expectancy from roughly 0.10–0.20 R to 0.30–0.40 R and an observed
OFMR resource use of about 1.2–1.6% CPU and 15 MB per instance, compared with
more than 100 MB in an earlier version. Measurement conditions are not
included, so see [Engineering Results](../system/result.md) before reusing
these figures.

The same notes report that a BTC-trained model performed differently on other
assets and identify execution and expectancy as remaining questions. They also
describe the strategy as long-only, making market-direction sensitivity an
explicit limitation.

## Ongoing questions

- Does improved feature parity also hold over larger, independently selected
  historical intervals?
- Are feature windows and triple-barrier outcomes stable across assets and
  market regimes?
- Does a regime filter improve net, out-of-sample expectancy after fees and
  realistic simulated execution?
- Do observed resource figures reproduce on the current build and target
  deployment host?

Record the commit, data interval, model/config hashes, split methodology,
execution assumptions, and raw output alongside future results.
