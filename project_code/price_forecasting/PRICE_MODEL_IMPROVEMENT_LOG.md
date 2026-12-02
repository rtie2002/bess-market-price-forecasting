# Four-price model improvement log — 2026-12-02

## Protocol and what is being tested

- Decision: two hours before each 30-minute target period. Inputs are only the 3 h and 2 h pre-dispatch forecast versions, forecast net demand, and calendar fields. The 1 h and 0.5 h versions, actual load/solar, realized capacity margin, and realized prices are excluded from prediction inputs.
- Baseline: the existing four-head TCN in `outputs/split_2p5m_0p5m/`. Training labels end on 15 September at 21:30 SGT, validation is 16–30 September (last labels are cut off before the first October decision), and October is the retrospective test month.
- This is **exploratory retrospective work**. October has already been inspected during several model-development turns. The October gains below therefore are not a fresh independent estimate of generalization. November has no labels, so no November MAE can be reported.
- All MAEs below are in S$/MWh equivalent. Market order is Energy / Primary / Contingency / Regulation.
- The numeric results below came from the local CPU run with seed 42. The margin TCN can use CUDA on a GPU machine; small training differences may change the selected checkpoint and backtest numbers.

Configuration update (2 December 2026): `config.yaml` now holds the default validation/test starts and both output-folder names. Running `train.py` and then `margin_expert.py` without flags selects the same 2.5-month/0.5-month October protocol as the commands below. A loader-only check reproduced **3,644 train, 716 validation, and 1,488 test** target windows; the September 1 command-line override reproduced **2,924/1,436/1,488**. No training or new price metrics were run for this configuration change.

Run-button update: `margin_expert.py` can now be the single entry point. It switches from a selected `.venv` Python to the active Conda Python before importing PyTorch, reuses a complete price baseline with matching split dates, or invokes `train.py` first if that baseline is missing or mismatched. This orchestration change has no new measured price result.

Plot update: the two-method October table now reports each method's MAE, RMSE, and training-P99 spike MAE. The margin-expert run exports every October day and Monday–Sunday week in `waveforms/daily/` and `waveforms/weekly/`, in addition to the overall and highlighted spike plots. The table can be regenerated from saved predictions without retraining; this changes presentation and CSV metrics, not forecasts.

## Experiments

| Candidate | 9月验证 MAE | 10月 MAE | Interpretation |
| --- | --- | --- | --- |
| Existing TCN | 15.89 / 0.17 / 0.37 / 0.57 | 29.19 / 13.11 / 16.23 / 16.73 | Baseline retained. |
| TCN + forecast net demand plus known outage feature | 16.22 / 0.17 / 0.37 / 0.54 | 30.20 / 13.13 / 16.27 / 16.77 | Rejected: no consistent improvement. Original run: `tcn_stress_feature_2p5m`. |
| TCN + 5× loss weight when training Primary >100 | 18.76 / 0.19 / 0.44 / 0.65 | 32.40 / 13.12 / 16.27 / 16.82 | Rejected: transformed Huber loss still learns the ordinary regime; validation and Energy worsen. Original run: `tcn_severe_weight5_2p5m`. |
| Separate histogram gradient boosting regressors, same current X, transformed y | 15.07 / 0.22 / 0.44 / 0.65 | 31.12 / 13.10 / 16.22 / 16.74 | Rejected: validation Energy improves, October does not. Fixed 200 iterations, 15 leaves, leaf minimum 20, learning rate 0.05. |
| Multi-output Extra Trees, raw prices | 15.76 / 1.05 / 1.25 / 1.43 | 30.96 / 10.28 / 13.49 / 14.08 | October reserve prices improve, but ordinary validation reserve prices worsen. Fixed 300 trees, min leaf 2, 0.8 feature fraction. Not selected. |
| Multi-output random forest, raw prices | 14.86 / 1.28 / 1.47 / 1.65 | 32.49 / 12.14 / 15.33 / 15.91 | Worse October than Extra Trees and worse validation reserves than TCN. Fixed 300 trees, min leaf 5. Not selected. |
| **TCN + Ridge-predicted capacity-margin expert** | **15.89 / 0.17 / 0.37 / 0.57** | **24.65 / 5.16 / 8.34 / 8.92** | Promising October result; no September degradation. It misses smaller held-out events, so keep as an experimental second stage rather than a proven final model. |
| **TCN + TCN-predicted capacity-margin expert** | **15.89 / 0.17 / 0.37 / 0.57** | **22.85 / 3.66 / 6.84 / 7.42** | Best October MAE for all four prices in this round; no September price degradation. It still misses smaller forward-held-out events. |

The two failed four-price TCN trials are archived in their output folders. Their optional modifications were removed from `train.py` to keep the main training code simple. The classical-model checks above were one-off diagnostics; both capacity-margin variants have a saved, rerunnable pipeline. The TCN margin variant is the recommended **experiment** for the October retrospective backtest.

## Capacity-margin model: exact mechanism

1. The training price CSV also contains `raw_capacity_margin_mw`. In the training fold, all six periods with a negative realized margin have Primary price 750; ordinary periods have positive realized margin. This margin is a **post-clearing outcome**, so it cannot be inserted into the price model's X for October or November.
2. Fit a separate margin forecaster from the same 12 **pre-decision** features to realized margin, using **training-fold rows only**. The first variant is Ridge (`alpha=10`). The stronger variant reuses the 48-step causal TCN encoder with **one scalar margin head**; it uses training-only median/IQR scaling and selects its epoch by September margin Huber loss. The target margin is supervised training information, never an inference input.
3. For validation/October, predict margin from available X. If predicted margin is below 0 MW, replace **all four price forecasts** with each market's median price among the six negative-margin training rows. The 0 MW threshold has physical meaning and was not optimized on October.
4. For November, refit the selected margin model and four-price scarcity expert on labels available by the first November decision, using the same cutoff as the price TCN refit. Predict margin from November pre-dispatch X. The November output contains four adjusted prices, predicted margin, and an activation flag.

This is a project-specific auxiliary-target and price-switch experiment, **not a reproduction of one paper**. [Luo & Weng (2019), *Applied Energy*](https://doi.org/10.1016/j.apenergy.2019.03.129) use a different two-stage route: forecast generation and map that forecast to price. [Liu et al. (2022), *Energy*](https://doi.org/10.1016/j.energy.2022.123417) support reserve-capacity information for forecasting extreme-price occurrence, but use logistic regression rather than our predicted-margin threshold and price medians. The generic TCN encoder is related to [Bai et al. (2018)](https://arxiv.org/abs/1803.01271); an electricity-price TCN example is [Shi & Wang (2024)](https://www.sciencedirect.com/science/article/pii/S0142061524003983). Time-split and evaluation principles are informed by [Lago et al. (2021), *Applied Energy*](https://doi.org/10.1016/j.apenergy.2021.116983). See the [before/after architecture figure](figures/architecture_before_after.svg) and the [English](TWO_STAGE_MODEL_EXPLAINED_EN.md) or [Chinese](TWO_STAGE_MODEL_EXPLAINED_ZH.md) explanation for the exact distinction.

## Results and limits

| Split | Predicted negative-margin periods | True negative-margin periods caught | False activations | Predicted-margin MAE |
| --- | ---: | ---: | ---: | ---: |
| Ridge, 16–30 Sep validation | 0 | 0 of 0 | 0 | 95.4 MW |
| Ridge, October | 22 | 19 of 26 | 3 | 88.9 MW |
| Margin TCN, 16–30 Sep validation | 0 | 0 of 0 | 0 | 79.0 MW |
| Margin TCN, October | 19 | 19 of 26 | 0 | 80.1 MW |

With the **correct training-only P99** spike definition, October spike MAE changes from TCN to the **margin TCN** expert: Energy 634.16→379.33, Primary 493.98→133.59, Contingency 639.26→261.73, Regulation 652.17→277.96. The October daily plot shows the expert misses the early 12 October spikes and does not infer the higher 1000/1200 reserve-price levels because those levels had not appeared in its fitting period.

Additional forward-event checks with train-only normalization and a one-week epoch-selection window: training before 28 July, the margin TCN detected **0/3** July 28 negative-margin periods, with no false activations; training before 4 September, it detected **0/1** September 4 period, with one false activation. The Ridge variant likewise detected 0/3 and 0/1. This approach recognizes the extreme October supply shortfall better than mild historical events; event sensitivity is not yet reliable.

Both November refits have **0 activations across 1,440 periods** (minimum predicted margin: Ridge 87.43 MW; margin TCN 3.29 MW), so their four November point prices currently equal the existing TCN refit prices. The added predicted-margin column can still be inspected, but there is no demonstrated November price improvement. The October result must not be presented as proof that November spike prices are solved.

## Evaluation correction and leakage audit

`PriceWindows` stores all aligned y rows internally but samples only the requested indices. An older metrics line computed the training P99 from that **entire storage array**, inadvertently including validation/October labels in the *reported spike threshold*. This did **not** enter model fitting, checkpoint selection, or price predictions; overall MAE and RMSE were unaffected. `train.py` now computes P99 from `train_dataset.indices` only, and the existing TCN metrics were re-exported with `--export-only --backtest-only`. For example, the Primary threshold changed from 6.27 to 6.12, and October spike count from 34 to 39. Avoid comparing old and corrected spike MAEs directly.

The new margin model uses realized margin only in fitting and retrospective scoring. Its validation, October, and November input arrays contain forecast features only. The first November decision still depends on an assumption that a price/margin outcome is available after its half-hour period ends; the source CSV has no publication timestamp. More importantly, repeated October analysis creates **research-selection bias** even without direct feature leakage. A future unseen labeled month or a competition evaluation is required for a reliable performance claim.

## Reproduce and inspect

From the BESS project root in the environment with PyTorch and scikit-learn:

```powershell
python project_code/price_forecasting/margin_expert.py
```

This one entry point builds the four-price TCN first if its complete saved run is missing or has a different split; otherwise it reuses that run. It then fits the margin TCN and combines the predictions. Its outputs are under `project_code/price_forecasting/outputs/margin_tcn_expert_2p5m/`: `metrics.csv`, aligned validation/October prediction CSVs, `november_predictions.csv`, margin checkpoints and settings, learning curve, October comparison table, and `waveforms/` with overall, spike-day, and spike-week plots. To reproduce the faster Ridge control, run `python project_code/price_forecasting/margin_expert.py --margin-model ridge --run-name margin_expert_2p5m`. The 31 daily and five weekly **TCN baseline** plots remain under `outputs/split_2p5m_0p5m/waveforms/`.

## Next research step

The data contain only six negative-margin training periods across three events. Before adding another neural architecture, acquire more *genuinely available* scarcity episodes or a verified supply-capacity forecast. Then evaluate the margin gate and price expert with rolling origin, event-held-out folds, false alarms, and the bidding team's revenue metric. Changing the four-price TCN loss alone cannot provide missing examples of the 1000/1200 reserve-price regime.
