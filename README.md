# BESS Market Price Forecasting

Research code for predicting four synthetic half-hour market prices: Energy, Primary Reserve, Contingency Reserve, and Regulation.

## Run on the training machine

The competition CSVs are not stored in Git. Place them in the existing `BESS/` layout:

```text
BESS/
  (Part 1) Phase_1_Competition_Training_Datasets/
    training_pre_dispatch_forecasts.csv
    training_market_clearing_prices.csv
  Phase_1_Competition_Test_Dataset/
    november_pre_dispatch_forecasts.csv
```

From the BESS directory, with the desired Conda environment active:

```powershell
python -m pip install -r requirements.txt
python project_code/price_forecasting/train.py
```

`train.py` creates the local wide dataset if needed and saves metrics, models, forecasts, and plots. If VS Code starts it with `.venv` while Conda `nilm` is active in the terminal, it restarts under the active Conda Python before importing PyTorch.

The training script uses 3-hour and 2-hour forecasts to predict each target period two hours ahead. It trains on July–August 2026, selects a checkpoint using September labels available by the first October decision, and reports an October retrospective backtest. It then fits a separate model using labels available by the first November decision and writes 1,440 November predictions. Source data, generated datasets, checkpoints, and output files remain local and are ignored by Git.

Read [TCN_PIPELINE.md](project_code/price_forecasting/TCN_PIPELINE.md) for the data split, features, normalization, and output file descriptions. The earlier [PIPELINE.md](project_code/price_forecasting/PIPELINE.md) documents a retired design and has commands that no longer apply.
