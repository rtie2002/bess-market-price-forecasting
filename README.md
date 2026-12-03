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

The entry point creates the training dataset if needed, runs or reuses the current models, and saves the four-market forecast and October reports in `project_code/price_forecasting/outputs/combined_forecast/`. Energy uses the four forecast vintages for its base price and the three earlier vintages for its capacity-margin decision.

See the [forecasting workflow and folder guide](project_code/price_forecasting/README.md).
