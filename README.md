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
python project_code/price_forecasting/run_forecast.py
```

The entry point trains the shared AdaLN TCN from scratch and saves its November forecast and October report in `project_code/price_forecasting/outputs/adaln_fixed_50mw/`. The network predicts four prices and one capacity margin. Only the Energy head receives the additional 0.5h forecast update. The forecast triggers scarcity prices when the predicted margin is below +50 MW. Use `--backtest-only` for an October-only training run.

See the [forecasting workflow and folder guide](project_code/price_forecasting/README.md).
