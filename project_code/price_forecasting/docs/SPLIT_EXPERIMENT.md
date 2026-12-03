# October backtest: two chronological training/validation splits

> Historical experiment. The separate-model training scripts were removed from the active project. To reproduce the old commands, use Git revision `a8688ec`. The current entry point is [run_forecast.py](../run_forecast.py).

This is a single-seed (`42`) split ablation on the unmodified TCN, with the
current `config.yaml` settings (`batch_size: 64`). No data augmentation or
batch normalization was used. Both runs predict the **same 1,488 October
half-hours**. Neither run performs the separate November refit.

| Run | Price-label training cutoff (SGT) | Validation targets (SGT) | Train windows | Validation windows | Selected epoch |
|---|---|---|---:|---:|---:|
| `split_2m_1m` | 31 Aug 21:30 | 1–30 Sep, ending 30 Sep 21:30 | 2,924 | 1,436 | 32 |
| `split_2p5m_0p5m` | 15 Sep 21:30 | 16–30 Sep, ending 30 Sep 21:30 | 3,644 | 716 | 24 |

The final four training/validation boundary periods are excluded when their
prices could not yet be known at the first two-hour-ahead decision of the next
split. September 4's spike enters training in the second run; September 23's
spike remains in its validation period.

## October test results (S$/MWh)

All spike metrics below use the **same thresholds**, the July–August
training-set P99 values from `split_2m_1m`. The automatic `metrics.csv` in
each run recomputes P99 from its own training fold, so its spike MAE columns
should not be compared directly across runs.

| Market | Split | Overall MAE | RMSE | Non-spike MAE | Spike MAE | Spike periods |
|---|---|---:|---:|---:|---:|---:|
| Energy | 2m / 1m | **28.48** | **114.88** | **13.95** | **649.86** | 34 |
| Energy | 2.5m / 0.5m | 29.19 | 118.33 | 14.07 | 675.92 | 34 |
| Primary | 2m / 1m | 13.11 | 97.93 | 0.16 | 566.71 | 34 |
| Primary | 2.5m / 0.5m | 13.11 | 97.90 | 0.16 | 566.53 | 34 |
| Contingency | 2m / 1m | 16.23 | 120.95 | 0.34 | 675.94 | 35 |
| Contingency | 2.5m / 0.5m | 16.23 | 120.90 | 0.34 | 675.70 | 35 |
| Regulation | 2m / 1m | 16.71 | 123.68 | 0.52 | 689.07 | 35 |
| Regulation | 2.5m / 0.5m | 16.73 | 123.67 | 0.53 | 689.19 | 35 |

Energy MAE worsens by 0.71 S$/MWh, and its spike MAE worsens by
26.06 S$/MWh. The other three markets are effectively unchanged at this
precision. On the **shared** September 16–30 validation periods, Energy MAE
is 16.16 for the first run and 15.89 for the second. That small validation
gain did not carry over to October. The two reported validation Huber losses
should not be compared directly because they cover different dates.

This result does not show that more training data is intrinsically harmful:
the runs use one seed and select different stopping epochs from different
validation periods. It shows that this **specific split change did not fix
October spikes**. October has now been inspected for this split choice, so
avoid repeatedly optimizing split dates against the same October test.

## Reproduce

From the repository root, in the intended Python environment:

```powershell
python project_code/price_forecasting/train.py --validation-start 2026-09-01 --run-name split_2m_1m --backtest-only
python project_code/price_forecasting/train.py --validation-start 2026-09-16 --run-name split_2p5m_0p5m --backtest-only
```

Each run writes metrics, predictions, a checkpoint, and plots to its own
`project_code/price_forecasting/outputs/<run-name>/` directory. Running
`train.py` without flags now uses the September 16 validation start and
`split_2p5m_0p5m` output name configured in `config.yaml`.
