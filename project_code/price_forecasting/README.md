# Four-market forecast

Open [run_forecast.py](run_forecast.py) in VS Code and click **Run Python File**. Select the Conda interpreter with PyTorch installed (for example, `nilm`). From the BESS repository root, the equivalent command is:

```powershell
python project_code/price_forecasting/run_forecast.py
```

This builds the local training dataset if needed, trains or reuses the two price TCNs and the 1h margin TCN, produces October metrics and waveforms, and refits the models if needed to generate the four November price columns. Energy uses the four-vintage base price and the three-vintage scarcity decision. Primary, Contingency and Regulation use the three-vintage two-stage model.

| Location | Responsibility |
| --- | --- |
| `run_forecast.py` | Single entry point and price combination |
| `config.yaml` | Model, training, and chronological split settings |
| `dataset_preprocessing.py` | Build the cleaned training table from the competition CSVs |
| `train.py`, `margin_expert.py` | Reusable price and capacity-margin training and inference |
| `models/tcn.py` | Shared neural network architecture |
| `plot_results.py` | Report and waveform renderer used by the entry point |
| `experiments/` | Standalone research trials and diagnostic plots |
| `docs/`, `figures/` | Model explanations, experiment log, and diagram source |
| `dataset/`, `outputs/` | Local generated data, checkpoints, and results |

The main reports are in `outputs/combined_forecast/`:

- `november_predictions.csv` contains 1,440 rows with the timestamp and four price columns.
- `november_diagnostics.csv` adds predicted capacity margin and the scarcity trigger.
- `metrics.csv` and `october_metrics_comparison.png` compare the combined forecasts with the 1h two-stage baseline.
- `waveforms/` contains full-month, weekly, and daily October overlays.

The original model results remain in their own output folders. To regenerate the October report without a November refit, add `--backtest-only`. The first complete run can take several minutes because it fits up to three networks. Later runs can reuse saved results with matching settings.

## Research scripts

These scripts are outside the one-click workflow. Keep them for reproduction and further research.

| Scripts in `experiments/` | Purpose |
| --- | --- |
| `combine_conditioned_price.py`, `energy_vintage_residual.py`, `ensemble_margin.py` | Alternative blends, residual corrections, and seed averaging |
| `margin_decomposition.py`, `margin_outage_extrapolation.py`, `margin_stress_feature.py` | Historical capacity-margin experiments |
| `event_holdout.py`, `scarcity_detector.py`, `plot_forecast_vintages.py` | Historical event validation, diagnostic classifier, and vintage comparison |

From the `price_forecasting` directory, run a research module with `python -m experiments.energy_vintage_residual`, replacing the module name for the chosen trial. The architecture diagrams can be regenerated there with `python -m figures.plot_energy_model_architecture`.

See the [Energy model architecture and results](docs/ENERGY_FORECAST_VINTAGE_EXPERIMENT_ZH.md), [experiment history](docs/PRICE_MODEL_IMPROVEMENT_LOG.md), and [training-machine access](TRAINING_MACHINE_ACCESS.md).
