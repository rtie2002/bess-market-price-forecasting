# Four-market TCN: first executable run

Run from the BESS project root:

```powershell
python -m pip install -r requirements.txt
python project_code/price_forecasting/dataset_preprocessing.py
python project_code/price_forecasting/train.py
python project_code/price_forecasting/plot_results.py
```

The first command trains a TCN on July–August 2026, chooses the checkpoint with the lowest September transformed-price Huber loss available by the first October decision, evaluates that unchanged checkpoint on October, and refits a **separate** November model using labels available by the first November two-hour decision. It exports CSVs and checkpoints to `outputs/tcn_first_run/`. The second command renders PNGs in a separate process because this Windows Python environment has conflicting OpenMP copies when PyTorch and Matplotlib are used in one process.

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
| `loss_history.png`, `october_price_overlay.png`, `october_12_price_overlay.png` | Training curve and actual-versus-predicted plots. |

The October backtest is retrospective: the code loads October rows from the official training forecast file and predicts without using October prices as inputs. Its prices are used **only** for metrics. The first October decision is 2026-09-30 22:00 SGT, so the final four September price labels are excluded from checkpoint selection. The first November decision is 2026-10-31 22:00 SGT. For the separate final refit, the code assumes a clearing price becomes available after its 30-minute delivery period; thus it excludes October 31 periods after 21:30. The source price file does not provide a publication timestamp, so this assumption needs confirmation before operational deployment.
