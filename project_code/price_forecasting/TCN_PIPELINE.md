# Four-market TCN: first executable run

Run from the BESS project root:

```powershell
python -m pip install -r requirements.txt
python project_code/price_forecasting/train.py
```

Install the dependencies once. Then run `train.py` directly or click Run in VS Code. It creates the wide training CSV if needed, trains a TCN on July–August 2026, chooses the checkpoint with the lowest September transformed-price Huber loss available by the first October decision, evaluates that unchanged checkpoint on October, and refits a **separate** November model using labels available by the first November two-hour decision. It exports CSVs and checkpoints to the `outputs/` subfolder named by `run_name` in `config.yaml` and renders PNGs through `plot_results.py` in a separate process to avoid the Windows PyTorch/Matplotlib OpenMP conflict.

The current configuration uses the original TCN without batch normalization and reads/writes `outputs/tcn_first_run/`. A separate run with BatchNorm1d after both convolutions was saved to `outputs/tcn_batch_norm/`; the user reported worse performance on the training machine. The BatchNorm implementation remains optional for ablations, but it is disabled by default. To repeat that experiment, set `use_batch_norm: true` and choose a distinct `run_name` before training.

`train.py --export-only` reloads the saved July–August checkpoint and re-exports the backtest without retraining. `train.py --refit-only` additionally retrains the separate November model without rerunning the backtest fit. These flags require an existing checkpoint and loss history.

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
