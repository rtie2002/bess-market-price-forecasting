# Four-market TCN: first executable run

> Historical experiment. The separate-model training scripts were removed from the active project. To reproduce the old commands, use Git revision `a8688ec`. The current entry point is [run_forecast.py](../run_forecast.py).

Run from the BESS project root:

```powershell
python -m pip install -r requirements.txt
python project_code/price_forecasting/train.py
```

Install the dependencies once. Then run `train.py` directly or click Run in VS Code. Its default split and output name come from [`config.yaml`](../config.yaml): training targets through 15 September 2026 (with a decision-time cutoff), validation from 16 September, and the October retrospective test. It creates the wide training CSV if needed, selects the checkpoint with September transformed-price Huber loss, evaluates that unchanged checkpoint on October, and refits a **separate** November model using labels available by the first November two-hour decision. It exports CSVs and checkpoints to `outputs/split_2p5m_0p5m/` and renders PNGs through `plot_results.py` in a separate process to avoid the Windows PyTorch/Matplotlib OpenMP conflict.

The `split` section of `config.yaml` sets `validation_start` and `test_start` in Singapore time; `runs` names the price and margin-expert result folders. `train.py` prints the first/last target and count for each split before training. The first 48 half-hours supply input history. A training or validation label is included only when its delivery ends before the next split's first two-hour-ahead decision. Changing split dates changes the scientific experiment: give the run folders new names to preserve old checkpoints and metrics.

`train.py --export-only` reloads the saved backtest checkpoint and re-exports its predictions without retraining. `train.py --refit-only` additionally retrains the separate November model without rerunning the backtest fit. These flags require an existing checkpoint and loss history for the selected run folder.

To compare training/validation durations with October fixed as the test set, use `--validation-start YYYY-MM-DD --run-name NAME --backtest-only`. These command-line values override the two corresponding defaults in `config.yaml` for that run. The 2-month versus 2.5-month experiment and its measured results are in [SPLIT_EXPERIMENT.md](SPLIT_EXPERIMENT.md). Use a distinct run name to preserve existing checkpoints and plots.

For the separate severe reserve-price warning experiment and its November risk-score output, see [SCARCITY_DETECTOR_EXPERIMENT.md](SCARCITY_DETECTOR_EXPERIMENT.md). Its warnings do not modify the four TCN price forecasts.

For the **price-changing** capacity-margin experiment, open `margin_expert.py` and click Run, or execute `python project_code/price_forecasting/margin_expert.py`. If the configured four-price baseline is missing or uses another split, this script runs `train.py` first. Otherwise it reuses the saved baseline. It then trains a separate one-output margin TCN and saves adjusted four-price predictions, metrics, checkpoints, and plots to `outputs/margin_tcn_expert_2p5m/`. The October comparison table includes MAE, RMSE, and spike MAE for both methods; `waveforms/daily/` and `waveforms/weekly/` cover every October day and Monday–Sunday week. When VS Code launches the repository `.venv` from an active Conda terminal, the script restarts under that Conda environment before importing PyTorch. The Ridge control is available with `--margin-model ridge --run-name margin_expert_2p5m`. See [PRICE_MODEL_IMPROVEMENT_LOG.md](PRICE_MODEL_IMPROVEMENT_LOG.md) for exact results, forward-event failures, and the November outcome.

## Inputs and targets

Each sample uses 48 previous half-hour **forecast-feature** rows plus the target period's known forecast features. At a two-hour decision lead, it uses only the 3-hour and 2-hour forecast versions. Inputs are load and solar forecasts, known outage MW, derived forecast net demand, and calendar features. No realized load, realized solar, price label, or future-issued 1-hour/0.5-hour forecast enters X. The model has a causal TCN history encoder and four separate price heads.

Inputs are scaled using training-period median/IQR, except zero-IQR outage inputs use their training standard deviation. Each price output is transformed separately using `asinh((price - training median) / training IQR)` and inverse-transformed before metrics and CSV export. No scaling parameter is fitted on September or October in the backtest.

## Files to read

| File | Meaning |
|---|---|
| `metrics.csv` | September validation and October test MAE, RMSE, bias, and spike MAE in S$/MWh. |
| `test_predictions.csv` | October actual and predicted prices at every half-hour. |
| `november_predictions.csv` | Four November point predictions from the separate July–October refit. November has no supplied true prices. |
| `november_predictions_pre_refit.csv` | November predictions from the July–August backtest checkpoint, for comparison only. |
| `best_model.pt`, `model_metadata.json` | July–August checkpoint and preprocessing constants used for October. |
| `november_model.pt`, `november_model_metadata.json` | Final refit checkpoint and its distinct preprocessing constants. |
| `loss_history.png`, `october_metrics_table.png` | Training curve and compact October metrics table. |
| `waveforms/overall.png` | All October half-hour actual and predicted prices. |
| `waveforms/weekly/`, `waveforms/daily/` | One actual-versus-predicted plot per calendar week (Monday–Sunday) and day. The first and last October weeks are partial. |

The October backtest is retrospective: the code loads October rows from the official training forecast file and predicts without using October prices as inputs. Its prices are used **only** for metrics. The first October decision is 2026-09-30 22:00 SGT, so the final four September price labels are excluded from checkpoint selection. The first November decision is 2026-10-31 22:00 SGT. For the separate final refit, the code assumes a clearing price becomes available after its 30-minute delivery period; thus it excludes October 31 periods after 21:30. The source price file does not provide a publication timestamp, so this assumption needs confirmation before operational deployment.

Spike thresholds in `metrics.csv` are the 99th percentile of **training-target rows only**. The 2026-12-02 metrics re-export fixes an earlier reporting error that used the full internal target storage array. Price predictions and overall MAE were unchanged by this correction.
