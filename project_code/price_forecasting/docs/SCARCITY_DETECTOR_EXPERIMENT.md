# Scarcity warning experiment for the four-price forecast

From `project_code/price_forecasting`, run `python -m experiments.scarcity_detector` after preparing
the wide training CSV. The script does not change the TCN or its price outputs.
It checks whether the 2-hour-ahead forecasts contain a warning signal for
**severe reserve-price periods**, defined before fitting as at least one of
Primary, Contingency, or Regulation exceeding S$100/MWh equivalent.

## Information and split

- Inputs: 2-hour forecast net demand (`forecast_load_mw_2h - forecast_solar_mw_2h`)
  and 2-hour known outage MW. Their sum, `stress_mw`, is a **scarcity proxy**,
  not an observed reserve margin or a market-clearing rule.
- No realized load, realized solar, actual capacity margin, target-period
  prices, or 1-hour/0.5-hour forecast vintages enter the detector.
- Training labels end at **15 September 2026 21:30 SGT**. Validation targets
  are 16–30 September through 21:30. October is an unchanged retrospective
  test. The first two-hour-ahead validation/test decisions exclude labels
  whose 30-minute delivery period has not ended.
- The two fixed candidates are a simple `stress_mw` score and a balanced
  logistic regression on net demand and outage. Each candidate flags values
  above the **98th percentile of its own training-negative scores**. This
  quantile expresses a training-period false-alert budget; it is not tuned
  with October labels. Balanced logistic scores are **not calibrated event
  probabilities**.

## Observed results

| Detector | Split | Severe half-hours | Alerts | Correct alerts | False alerts | Misses | Average precision |
|---|---|---:|---:|---:|---:|---:|---:|
| Stress only | Train | 6 | 80 | 6 | 74 | 0 | 0.266 |
| Stress only | Sep 16–30 | 0 | 13 | 0 | 13 | 0 | undefined |
| Stress only | October | 26 | 41 | 26 | 15 | 0 | 0.919 |
| Logistic | Train | 6 | 80 | 6 | 74 | 0 | 0.161 |
| Logistic | Sep 16–30 | 0 | 15 | 0 | 15 | 0 | undefined |
| Logistic | October | 26 | 42 | 26 | 16 | 0 | 0.916 |

The simple stress score is at least as useful as the fitted logistic model in
this run. October's 26 severe half-hours mostly belong to **one event**;
there are only six severe training half-hours and none in validation. The
October precision and average precision therefore do not establish that a
future severe event can be forecast reliably. Moreover, October has already
been inspected during model development; treat this as an exploratory
backtest, not an untouched final test.

As a cautionary counterexample, replacing every flagged reserve-price
forecast with its training-set maximum reduces October Primary MAE from
13.11 to 7.66 S$/MWh, but increases September 16–30 Primary MAE from
0.17 to 12.63 S$/MWh. **The script does not make that replacement.**

## November output

After the October backtest, a **separate** detector is fitted on labels whose
delivery period ends by the first November two-hour decision, using 32
historical severe half-hours. This relies on the existing pipeline's
assumption that each clearing price is available after its delivery period;
the source prices do not include a publication timestamp. The resulting
warning columns are joined, one-to-one, to the separately refitted TCN's
four November prices in
`outputs/scarcity_detector_2p5m/november_prices_and_warnings.csv`.
The file contains 1,440 half-hour targets and 26 stress-score alerts, mostly
on 19 November. **November has no supplied true prices**, so these alerts
cannot yet be assessed. The bidding algorithm should treat the score as a
risk input; the existing four point forecasts are not modified.

The script also saves `metrics.csv`, period-level diagnostics, both logistic
model files, `settings.json`, and `november_warnings.csv` in the same folder.

## Next experiment

Evaluate a small event-aware price model against the existing TCN, using
training-period events in chronological order and September 16–30 to count
false alerts. Report normal-price MAE, severe-price MAE, missed periods,
false alerts per day, and the effect of warnings on the bidding strategy's
simulated BESS revenue. A larger TCN or uncalibrated hard price gate is not
supported by these results.
