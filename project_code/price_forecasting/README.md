# Four-market forecast

Open [run_forecast.py](run_forecast.py) in VS Code and click **Run Python File**. Select the Conda interpreter with PyTorch installed (for example, `nilm`). From the BESS repository root, the equivalent command is:

```powershell
python project_code/price_forecasting/run_forecast.py
```

The one-click experiment `adaln_fixed_50mw` trains one shared AdaLN TCN from scratch, evaluates it on October, and refits the same architecture for November. It has four price heads and one capacity-margin head. All heads see the forecasts available at 1h. Only Energy receives the 0.5h target-period forecast and its revisions. In October and November, a predicted margin strictly below +50 MW triggers the four training-set scarcity prices. The trigger is applied after prediction. Edit the `experiment` block in `config.yaml` to change the run name, calendar mode, or threshold. The [fixed-threshold experiment (中文)](docs/ADAPTIVE_SCARCITY_GATE_EXPLAINED_ZH.md) explains the original October comparison.

| Location | Responsibility |
| --- | --- |
| `run_forecast.py` | Single entry point and price combination |
| `config.yaml` | Model, training, and chronological split settings |
| `dataset_preprocessing.py` | Build the cleaned training table from the competition CSVs |
| `shared_train.py` | Training, evaluation, and November refit for the shared TCN |
| `forecast_data.py`, `scarcity.py` | Shared data loading, capacity-margin labels, and price switching |
| `models/tcn.py` | Shared neural network architecture |
| `plot_results.py` | Report and waveform renderer used by the entry point |
| `experiments/` | Standalone research trials and diagnostic plots |
| `docs/`, `figures/` | Model explanations, experiment log, and diagram source |
| `dataset/`, `outputs/` | Local generated data, checkpoints, and results |

The main reports are in `outputs/adaln_fixed_50mw/`:

- `november_predictions.csv` contains 1,440 rows with the timestamp and four price columns.
- `november_diagnostics.csv` adds predicted capacity margin and the scarcity trigger.
- `october_metrics_comparison.png` shows the final shared forecast's four market scores. The before/after scarcity diagnostics remain in `metrics.csv`.
- `waveforms/` contains full-month, weekly, and daily October overlays, plus a square spike close-up in `october_12_13_spike_closeup.png`.

The full training run can take several minutes and reruns with the same experiment name replace that experiment's outputs. Pass `--device cuda` to require GPU, or `--backtest-only` to train and produce only the October metrics and waveforms. The previous shared runs remain in `outputs/shared_price_margin/`.

## Research scripts

These scripts are outside the one-click workflow. Keep them for reproduction and further research.

| Scripts in `experiments/` | Purpose |
| --- | --- |
| `plot_ema_comparison.py` | Compare and plot the shared TCN's ordinary and EMA checkpoints |
| `event_holdout.py` | Validate the shared TCN on forward historical scarcity holdouts |
| `adaptive_scarcity_gate.py` | Fit a small scarcity switch on frozen AdaLN forecasts and compare it with the fixed switch |
| `plot_forecast_vintages.py`, `plot_paired_gpu_comparison.py`, `ensemble_margin.py` | Reproduce figures or scores from saved historical forecasts |
| `scarcity_detector.py` | Independent historical scarcity diagnostic |

From the `price_forecasting` directory, run a research module with `python -m experiments.plot_ema_comparison`, replacing the module name for the chosen trial. The architecture diagrams can be regenerated there with `python -m figures.plot_energy_model_architecture`.

See the [Energy model architecture and results](docs/ENERGY_FORECAST_VINTAGE_EXPERIMENT_ZH.md), [experiment history](docs/PRICE_MODEL_IMPROVEMENT_LOG.md), and [training-machine access](TRAINING_MACHINE_ACCESS.md).
