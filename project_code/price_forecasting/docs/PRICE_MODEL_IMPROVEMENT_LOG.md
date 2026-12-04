# Four-price model improvement log — 2026-12-02

> Historical experiment. The separate-model training scripts were removed from the active project. To reproduce the old commands, use Git revision `a8688ec`. The current entry point is [run_forecast.py](../run_forecast.py).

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

This is a project-specific auxiliary-target and price-switch experiment, **not a reproduction of one paper**. [Luo & Weng (2019), *Applied Energy*](https://doi.org/10.1016/j.apenergy.2019.03.129) use a different two-stage route: forecast generation and map that forecast to price. [Liu et al. (2022), *Energy*](https://doi.org/10.1016/j.energy.2022.123417) support reserve-capacity information for forecasting extreme-price occurrence, but use logistic regression rather than our predicted-margin threshold and price medians. The generic TCN encoder is related to [Bai et al. (2018)](https://arxiv.org/abs/1803.01271); an electricity-price TCN example is [Shi & Wang (2024)](https://www.sciencedirect.com/science/article/pii/S0142061524003983). Time-split and evaluation principles are informed by [Lago et al. (2021), *Applied Energy*](https://doi.org/10.1016/j.apenergy.2021.116983). See the [before/after architecture figure](../figures/architecture_before_after.svg) and the [English](TWO_STAGE_MODEL_EXPLAINED_EN.md) or [Chinese](TWO_STAGE_MODEL_EXPLAINED_ZH.md) explanation for the exact distinction.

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

## 2 December: resolving repeated October scarcity pulses

The daily waveform on 13 October shows a discontinuous transition near zero **realized** capacity margin. At 02:00 the realized margin is -35.956 MW and Primary is 750; at 02:30 it is +13.056 MW and Primary is 6.88; at 03:30 it is -9.876 MW and Primary returns to 750. The existing margin TCN predicts +160.5, +387.6, and +333.8 MW at these three periods respectively. Consequently, its `<0 MW` gate misses the later pulse. This is an error in the *predicted margin*, not a failure to apply the gate. A nearby threshold will also turn on at ordinary positive-margin periods. The four scarcity-price medians cannot represent new October 1000/1200 reserve-price levels: all six negative-margin training periods have Primary exactly 750 and Contingency about 765. This is an extrapolation limit of the supplied training events.

Further source-data audit on 3 December: on 13 October 03:30, the 2-hour forecast load is **7333.233 MW** but realized load is **7443.496 MW** (110.263 MW higher). Realized margin is just **-9.876 MW**, so the price switches to Primary 750; at 03:00 realized margin is **+17.832 MW** and Primary 6.776. A forecast error of this size near the zero-margin boundary can reverse the regime even when the forecast curve looks smooth. The training-only actual-load column is unavailable in the November test input and must not be inserted directly at prediction time. From 00:00–07:00 on that date, `raw_capacity_margin_mw + net_demand_mw` is approximately **7433.620 MW**, while at 07:30 it jumps to **8158.840 MW** despite the 2-hour `known_outage_mw_at_issue` staying at 1455.18 MW. This is an *inferred* supply-side change from retrospective labels, not an observable current feature. The dataset therefore has two distinct uncertainty sources: load-forecast error near a hard margin boundary and supply changes missing from the currently selected inputs. No claim is made that a larger TCN can recover these transitions from the same information.

Experiment W4: retain the 12 inputs, four-price TCN, 48-step window, chronological split, 0 MW gate, and scarcity-price medians. Change only the margin TCN's training loss to `Huber(predicted_scaled_margin, target_scaled_margin) × [1 + 4 exp(-max(realized_training_margin, 0)/300 MW)]`. Validation still uses the unweighted margin loss. This upweights near-zero and negative-margin **training** labels; it does not expose realized margin to inference. Run: `python project_code/price_forecasting/margin_expert.py --run-name margin_weighted4_300 --scarcity-weight 4 --scarcity-width-mw 300`.

| October test (S$/MWh equivalent) | Energy MAE | Primary MAE | Contingency MAE | Regulation MAE | Negative-margin periods caught | False activations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Saved unweighted margin TCN | 22.85 | 3.66 | 6.84 | 7.42 | 19/26 | 0 |
| W4, near-scarcity weighting | 23.33 | 4.16 | 7.34 | 7.92 | 19/26 | 1 |

W4 is **rejected**: it improves margin MAE only slightly (80.08→79.73 MW) while worsening all four price MAEs and spike MAEs. On 13 October it reduces some missed margin estimates but still predicts positive margin at 01:30, 03:30, 04:00 and 07:00. Merely increasing the margin regression weight does not identify short regime changes. The saved unweighted run is already better than the later screenshot table in this conversation (for example Energy 22.85 vs 23.45), but these are separate local runs and must not be presented as a new model gain.

Threshold-only diagnostic on the **saved** predictions: changing the gate from 0 to 50 or 100 MW produced essentially the same October price MAEs, while 150 MW worsened all four. A 200 MW gate gave Energy 22.64 but did not improve the other markets and is selected using the inspected October outcomes, so it is not a valid replacement. All threshold checks are exploratory, not independent test estimates.

Experiment W1 uses the same formula with coefficient **1** instead of 4. Run: `python project_code/price_forecasting/margin_expert.py --run-name margin_weighted1_300 --scarcity-weight 1 --scarcity-width-mw 300`.

| October test (S$/MWh equivalent) | Energy MAE / spike MAE | Primary MAE / spike MAE | Contingency MAE / spike MAE | Regulation MAE / spike MAE | Caught / false |
| --- | ---: | ---: | ---: | ---: | ---: |
| Saved unweighted margin TCN | 22.85 / 379.33 | 3.6595 / 133.59 | 6.8391 / 261.73 | 7.4248 / 277.96 | 19/26; 0 |
| W1 | **22.72 / 374.02** | **3.6593 / 133.58** | **6.8387 / 261.71** | **7.4244 / 277.95** | **20/26; 1** |

W1 is a **small exploratory October gain**: Energy MAE falls by 0.132 S$/MWh (0.58%); the other three changes are less than 0.001 S$/MWh, effectively tied. Margin MAE improves 80.08→79.69 MW. September price MAEs are unchanged because neither run activates its gate there. On 13 October W1 detects 01:30, but it still misses 02:00, 03:30–04:00, and 07:00 and incorrectly activates at 05:30. Its November refit has **zero activations**, as does the unweighted model; both produce the same four November price forecasts. October was repeatedly inspected before this run, so the gain is subject to selection bias. Keep the unweighted model as the default until an independent future labeled period or an event-held-out validation supports switching to W1. Full W1 metrics, predictions, and daily/weekly waveform plots are in `outputs/margin_weighted1_300/`.

The experiment is motivated by the general scarcity-regime relationship in [Mount et al., *Energy Economics*](https://www.sciencedirect.com/science/article/abs/pii/S0140988305000897) and by the distinction between spike and ordinary regimes in [*A probabilistic forecast methodology for volatile electricity prices in the Australian National Electricity Market*, *International Journal of Forecasting*](https://doi.org/10.1016/j.ijforecast.2023.12.003). The weighted Huber formula is **our adaptation**, not an implementation claimed by either paper. No AdaLN or larger encoder was added: six negative training periods cannot establish that a higher-capacity architecture will recover the missing within-event switches.

## 3 December: auxiliary net-demand-error target

Experiment A1 adds a second output head to the capacity-margin TCN: the realized minus 2-hour-forecast **net demand**. Its realized training label is read from the historical clearing CSV; at validation, October, and November inference the model sees only the same 12 pre-decision inputs as before. The margin output still controls the original 0 MW price switch. The auxiliary target has its own training-only median/IQR scaling, and its Huber loss has weight 0.25. The price TCN, train/validation/test dates, event price medians and gate are unchanged. Run: `python project_code/price_forecasting/margin_expert.py --run-name margin_multitask_demand_025 --aux-demand-weight 0.25`.

| October test | Energy MAE | Primary MAE | Contingency MAE | Regulation MAE | Margin MAE | Caught / false |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| W1 single margin target | 22.7218 | 3.65927 | 6.83873 | 7.42442 | 79.689 MW | 20/26; 1 |
| A1 margin + demand-error targets | **22.7218** | **3.65927** | **6.83873** | **7.42442** | 79.242 MW | 20/26; 1 |

The margin regression error improves by 0.447 MW, but the **binary gate decisions are identical**, so all four price predictions are identical. On the [13 October daily waveform](../outputs/margin_multitask_demand_025/waveforms/daily/2026-10-13.png), the second and third scarcity pulses are still missed. A1 is not promoted. Its November refit also has zero activations. This illustrates why improving average margin MAE alone is not sufficient: the outcome depends on the sign of margin near zero.

## 3 December: further causal-input ablations

All runs below reuse the same 2-hour decision, 48-step input window, training through 15 September, September checkpoint selection, October retrospective test, four-price baseline, and training-only scarcity-price medians. Prices are S$/MWh equivalent. They are exploratory because October has already been inspected repeatedly. Daily and weekly waveform PNGs are saved in every run's `waveforms/` folder.

| Run | Mechanism | Oct Energy / Primary / Contingency / Regulation MAE | Negative-margin caught / false alarms | Oct margin MAE |
| --- | --- | --- | --- | ---: |
| Existing unweighted margin TCN | direct margin regression, 0 MW gate | 22.85 / 3.6595 / 6.8391 / 7.4248 | 19/26; 0 | 80.08 MW |
| `margin_event_head_02` | add weighted binary scarcity head, gate at probability 0.5 | 29.19 / 13.11 / 16.23 / 16.73 | **0/26; 0** | see metrics CSV |
| `margin_outage_extrapolation` | clip outage input at training maximum; extrapolate margin using fitted supply/outage slope −0.972 | 23.29 / 4.16 / 7.34 / 7.92 | 18/26; 0 | 79.50 MW |
| `margin_stress_feature` | add forecast net demand + known outage as 13th causal feature of margin model | 22.97 / 3.6593 / 6.8378 / 7.4225 | 19/26; 0 | 78.37 MW |
| `margin_decomposed` | two heads for inferred available supply and realized-minus-forecast net demand; subtract predictions | 23.41 / 4.16 / 7.33 / 7.92 | 17/26; 1 | 79.17 MW |

The event classifier sees only six negative-margin half-hours in the fitting fold. Its highest October probability was 0.333, below the preset 0.5 threshold; it therefore never activated. Retuning that threshold on October would create test-set selection bias. The outage extrapolation slope was fitted on training rows only, but the simple correction worsened the gate. The explicit stress feature and supply/demand decomposition slightly improved *average* margin MAE without improving the crucial near-zero sign decisions. None of these runs is promoted.

The decomposed supply label is almost piecewise constant: its training IQR is roughly 0.0006 MW from numerical rounding. Using that as a divisor initially made the target unusable; the trial was interrupted and rerun with the **training standard deviation** whenever its IQR was below 1 MW. Only the corrected run is reported. The target is retrospective supervision, never an inference input. Training-machine SSH to the configured host was refused for lack of authentication, so all these runs were executed in the local CPU PyTorch environment; they did complete and produce the linked PNGs.

## 3 December: conditioned four-price TCN and forecast lead audit

The price TCN was modified with an **optional current-feature affine modulation** of its final causal history context: `context' = context × (1 + gamma(current)) + beta(current)`. The new linear modulation is zero-initialized; the original model remains the default. Run `python project_code/price_forecasting/train.py --run-name tcn_current_conditioned --condition-current --backtest-only`. It selected epoch 28 on September. The conditioned four-price TCN alone had October MAE 25.64 / 13.1039 / 16.1762 / 16.7132 versus original 29.19 / 13.1053 / 16.2266 / 16.7296. No change was made to the 2-hour feature availability rule.

Combining its four prices with the **unchanged saved margin-TCN gate and training scarcity medians** yielded Energy 22.4478, Primary 3.6609, Contingency 6.8418, Regulation 7.4158. The conditioned Energy price improves, but Primary/Contingency slightly worsen. An a priori **equal-weight average** of the original and conditioned deep price TCNs, followed by the same margin gate, gave:

| October test MAE, S$/MWh equivalent | Energy | Primary | Contingency | Regulation |
| --- | ---: | ---: | ---: | ---: |
| Original price TCN + margin TCN | 22.8538 | 3.6595 | 6.8391 | 7.4248 |
| Two price TCNs, 50/50 + same margin TCN | **22.4516** | **3.6584** | **6.8329** | **7.4074** |

Energy spike MAE improves 379.33→374.75, while the other three spike MAEs change only slightly and in the unfavorable direction. The gate decisions remain 19/26 true negative-margin detections with zero false alarms; the 13 October repeated pulses are still missed. This is an **exploratory October gain in ordinary-regime pricing**, not a solved spike model. The combined waveform is [here](../outputs/conditioned_blend_0.5_plus_margin/waveforms/daily/2026-10-13.png). November was not generated for this trial; the conditioned price model was intentionally backtest-only. The separate EMA flyer says EMA will specify the applicable data cutoff with the datasets; the cutoff is not in the supplied flyer pages 3–4. Thus the 2-hour lead remains an assumption to verify.

As a **counterfactual only**, the loader was parameterized to use every forecast vintage issued by the selected decision lead. At 0.5h, the four-price TCN selected epoch 28, and a matching margin TCN was trained on 3h, 2h, 1h, and 0.5h forecasts. The 0.5h split has 3 more eligible training labels than the 2h split because its first validation decision is later; this protocol difference is disclosed. Results:

| October test | Energy MAE | Primary MAE | Contingency MAE | Regulation MAE | Margin MAE | Negative-margin caught / false |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2h original two-stage | 22.85 | 3.66 | 6.84 | 7.42 | 80.08 MW | 19/26; 0 |
| **0.5h counterfactual** | **18.40** | **3.63** | **6.66** | **7.13** | **53.18 MW** | 18/26; 1 |

Newer forecasts improve overall point MAE, especially Energy, but **not the exact pulses**: Energy spike MAE goes from 379.33 to 385.62. At 03:30 on 13 October, even the 0.5h forecast net demand is 7343.334 MW, about 100.16 MW below realized 7443.496 MW. The [daily waveform](../outputs/margin_lead_0p5/waveforms/daily/2026-10-13.png) still misses the short event. Do not use 0.5h features in an operational submission until the actual bidding cutoff is documented. The November path is intentionally disabled for non-2h leads.

One-hour counterfactual: the four-price TCN alone had October MAE 27.237 / 13.102 / 16.165 / 16.652. The matching one-hour margin TCN was trained from the same 3h, 2h and 1h released forecast versions and combined with training-only scarcity medians. It achieved October **19.770 / 2.653 / 5.789 / 6.333** MAE, **21/26** negative-margin detections and **zero** false alarms; margin MAE was **63.63 MW**. The Energy and Primary spike MAEs were **338.73 and 95.51**, respectively, improving on the 2h two-stage **379.33 and 133.59**. See [13 October waveform](../outputs/margin_lead_1h/waveforms/daily/2026-10-13.png). This is the strongest observed spike result but **only valid for a one-hour decision**. The EMA flyer states the applicable cutoff will be supplied with datasets; it does not itself authorize the one-hour forecast version. Until that cutoff is confirmed, this result must not be used for the formal 2h pipeline or claimed as a deployable competition result.

A separate **2h current-feature-conditioned margin TCN** used the same affine modulation idea as the conditioned price model, without changing its inputs or gate. Its October margin MAE fell from 80.08 to **78.28 MW**, but four-price MAE worsened to **23.42 / 4.16 / 7.34 / 7.92**. It caught 19/26 negative-margin periods with one false activation. See [daily waveform](../outputs/margin_conditioned_2h/waveforms/daily/2026-10-13.png). This is another example of average margin error and scarcity sign accuracy diverging; it is not promoted.

## 3 December: physically consistent near-scarcity augmentation (2h)

Training has 74 target periods with actual margin below 300 MW, including only six negative-margin periods. `ShiftedDemandWindows` adds four **training-only** counterfactuals for each of those 74 periods: shift both available forecast-load vintages and forecast net demand by ±60 or ±120 MW, and shift the margin target by the opposite amount. The historical input window is unchanged; no synthetic validation/October rows are made. This assumes a demand perturbation passes one-for-one into realized net demand while supply and forecast error stay fixed. It is a modeling hypothesis, not a supplied competition rule. Run `python project_code/price_forecasting/margin_expert.py --run-name margin_shift_aug_2h --augment-demand-shifts --backtest-only`.

| October, 2h protocol | Energy MAE | Primary MAE | Contingency MAE | Regulation MAE | Energy spike MAE | Negative margin caught / false |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original price TCN + original margin TCN | 22.8538 | 3.6595 | 6.8391 | 7.4248 | 379.33 | 19/26; 0 |
| Original price TCN + augmented margin TCN | 22.0474 | 3.1614 | 6.3431 | 6.9326 | 346.90 | **22/26; 2** |
| Equal average of original and conditioned price TCNs + augmented margin TCN | **21.7210** | **3.1597** | **6.3375** | **6.9131** | **345.37** | **22/26; 2** |

The augmented margin model has *worse overall margin MAE* (82.68 vs 80.08 MW) yet better price MAE because it catches three more scarce periods. Its two false alarms cost substantially, so false-positive analysis is still needed. The best 2h combined run is in `outputs/conditioned_blend_0.5_plus_margin_margin_shift_aug_2h/` with [13 October waveform](../outputs/conditioned_blend_0.5_plus_margin_margin_shift_aug_2h/waveforms/daily/2026-10-13.png). These are retrospective results selected after inspecting October and require a future unseen month or event-held-out folds before claiming generalization.

### GPU reproduction on training machine

The clean training-machine checkout at `D:/Raymond/BESS` has an RTX 4090 and the `nilm` Conda environment with PyTorch 2.6.0+CUDA 12.4. The changed training scripts were copied there after confirming Git status was clean. Running `margin_expert.py --run-name gpu_margin_shift_aug_2h --augment-demand-shifts --backtest-only` yielded a **same-machine** comparison against its existing `margin_tcn_expert_2p5m` run:

| GPU October test | Energy MAE / spike MAE | Primary MAE / spike MAE | Contingency MAE / spike MAE | Regulation MAE / spike MAE | Caught / false |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPU original margin TCN | 23.455 / 408.182 | 4.166 / 152.664 | 7.368 / 281.845 | 7.968 / 298.095 | 18/26; 0 |
| GPU augmented margin TCN | **21.949 / 347.619** | **2.670 / 95.578** | **5.874 / 221.784** | **6.478 / 238.170** | **22/26; 1** |

GPU and CPU select different checkpoints despite the same seed; compare candidates only within the same machine. The GPU metrics and [13 October waveform](../outputs/gpu_margin_shift_aug_2h/waveforms/daily/2026-10-13.png) were copied back into the local `outputs/gpu_margin_shift_aug_2h/` directory. Four negative-margin October periods remain undetected. No November final refit was run for the GPU augmented model yet; this is a retrospective experiment.

### Historical event-held-out check

To test whether the October gain transfers to other scarcity episodes, `event_holdout.py` retrained the original and augmented margin TCN using only data before each event. The preceding week supplied validation checkpoints; the event day was not used for training or checkpoint selection. Both models missed **all** negative-margin periods on both event days:

| Held-out event | True scarce periods | Original caught / false | Augmented caught / false | Original margin MAE | Augmented margin MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| 28 July | 3 | 0 / 0 | 0 / 0 | 164.98 MW | 191.50 MW |
| 4 September | 1 | 0 / 0 | 0 / 0 | 93.53 MW | 119.86 MW |

The [July](../outputs/event_holdout/2026-07-28_augmented/event_margin_waveform.png) and [September](../outputs/event_holdout/2026-09-04_augmented/event_margin_waveform.png) margin waveforms show the failure. With even less training history, the augmented model also has higher margin MAE on these days. The strong October improvement is therefore **not validated as generalizable**; it remains an exploratory backtest. The event CSV and plots are in `outputs/event_holdout/`.

### GPU seed robustness: seed 7

The same augmented two-hour margin TCN was retrained on the GPU with `--seed 7`, keeping the same price baseline, split, augmentation and September checkpoint rule. Its October MAE was **22.4605 / 3.1694 / 6.3739 / 6.9761** across Energy / Primary / Contingency / Regulation; it detected **22/26** negative-margin periods with **two** false activations. The previous GPU seed's MAE was 21.949 / 2.670 / 5.874 / 6.478 with one false activation. The [13 October waveform](../outputs/gpu_margin_shift_aug_seed7/waveforms/daily/2026-10-13.png) still misses a short central spike. This run is worse, so no seed is selected using October; the difference confirms that training randomness matters.

### GPU seed robustness: seed 99

The same protocol with `--seed 99` yielded October MAE **23.2906 / 3.6689 / 6.8735 / 7.4747**, with **20/26** negative-margin periods caught and one false activation. The Energy spike MAE was **401.59**, versus 347.62 for seed 42 and 347.62 for seed 7 (those two still differ in false alarms and ordinary MAE). Its [13 October waveform](../outputs/gpu_margin_shift_aug_seed99/waveforms/daily/2026-10-13.png) misses another short scarcity pulse. Across seeds 42, 7 and 99, the October result varies substantially; combined with historical event-held-out failure, there is no evidence to promote augmentation as a robust final model.

### GPU margin ensemble

An equal mean of the three augmented GPU margin predictions (seeds 42, 7 and 99), with the unchanged 0 MW gate, reproduces seed 42's October prices exactly. MAE was 21.949 / 2.670 / 5.874 / 6.478 and spike MAE was 347.619 / 95.578 / 221.784 / 238.170. The ensemble caught 22 of 26 negative-margin periods with one false activation. It offers no incremental October price gain. [13 October waveform](../outputs/gpu_margin_ensemble/waveforms/daily/2026-10-13.png).

### October missed-event threshold diagnostic

The four missed intervals had predicted margins of 105.77, 331.47, 62.19 and 48.16 MW, respectively. A 100 MW gate catches both October 13 pulses at 03:30 and 04:00, but increases October false activations from 1 to 7 and worsens all four MAEs to 23.19 / 4.67 / 7.87 / 8.47. At 150 MW, detection rises to 25/26 with nine false activations. The last miss had actual margin -694.21 MW and predicted margin +331.47 MW. This retrospective diagnostic supports retaining the original gate and investigating predictive supply/demand differences between misses and false alarms. [October 13 waveform](../outputs/gpu_margin_ensemble/threshold_diagnostic_2026-10-13.png).

## Next ablations

1. Add 3h-to-2h load and solar revisions to the margin TCN. Net-demand revision is their difference, so omit the redundant column. Compare with the same-machine, unaugmented margin TCN.
2. Add short-horizon changes in forecast net demand and known outage, then test publication-aligned bid-stack summaries separately.
3. Compare a current-period MLP plus the history TCN against the original single encoder.
4. Compare margin quantile loss with the point loss. Report risk detection separately from four-market price error.
5. Test contiguous, training-only forecast-error augmentation. Advance candidates using chronological event-held-out folds. Report October MAE, spike MAE, detection and false alarms, and an October 13 waveform for each trial.

### Ablation 1: forecast revisions

Added only the 3h-to-2h load and solar differences. October MAE (Energy / Primary / Contingency / Regulation) changed from 22.854 / 3.660 / 6.839 / 7.425 to 22.914 / 3.660 / 6.840 / 7.426. Spike MAE changed from 379.330 / 133.590 / 261.726 / 277.962 to 381.756 / 133.611 / 261.763 / 278.002. Detections rose from 19/26 to 20/26 and false activations rose from zero to one. Do not carry revisions into the standalone short-pressure ablation. [Daily waveform](../outputs/margin_forecast_revisions/waveforms/daily/2026-10-13.png).

### 0.5h Energy correction and 1h scarcity gate

On the same 1,488 October targets and 37 Energy P99 periods, Energy MAE / ordinary MAE / spike MAE were: 1h baseline 19.770 / 11.637 / 338.728; 0.5h direct concat 18.398 / 9.034 / 385.618; 0.5h base price with 1h gate 17.164 / 9.034 / 335.971; additive correction 18.378 / 10.069 / 344.217; gated correction 18.379 / 10.050 / 345.022. Both MLPs used 705 ordinary September rows. That month also selected the saved 1h checkpoint, so this is an exploratory backtest rather than a clean rolling-origin residual fit. Both MLPs leave all 21 original scarcity activations unchanged. The simple price/gate combination is the strongest observed Energy candidate and requires chronological event-held-out validation. Auxiliary service outputs were not modified by the candidate. [Metrics](../outputs/energy_vintage_residual/metrics_comparison.png) and [October 13 waveform](../outputs/energy_vintage_residual/october_13_energy.png).

## Adaptive scarcity switch with frozen AdaLN

This GPU experiment trained a four-weight switch separately from the shared AdaLN TCN. The switch uses the 1h net-demand and outage forecasts and their revisions relative to the 2h forecasts. A linear layer followed by `tanh` predicts a threshold between −150 and +150 MW. When the frozen TCN's predicted margin falls below that threshold, the switch sends each market to its existing training-set scarcity median. The TCN checkpoint and all four scarcity medians are held fixed across the October comparisons.

The switch was fitted on 336 forward-predicted July–August rows with three negative-margin half-hours from one event. September calibration used 1,102 forward-predicted rows with one negative-margin half-hour. The selection rule allowed at most one additional false activation over the fixed 0 MW switch and broke ties in favor of fewer false activations and the simpler switch. It retained 0 MW.

| October switch | Negative-margin half-hours detected | False activations | Energy MAE | Energy P99 spike MAE |
| --- | ---: | ---: | ---: | ---: |
| Fixed 0 MW, selected in September | 21/26 | 0 | 15.30 | 306.98 |
| Adaptive with 50% adjustment | 23/26 | 2 | 15.27 | 305.97 |
| Full adaptive adjustment | 25/26 | 7 | 16.59 | 359.24 |
| Fixed +50 MW, October diagnostic | 23/26 | 1 | 14.81 | 287.55 |

The full adaptive switch recovered four missed scarcity half-hours and increased both Energy error measures. The half adjustment yielded little net change in price accuracy. The +50 MW result is an October diagnostic. September provided one positive half-hour for selecting the switch, and the production pipeline retains its fixed 0 MW switch. Spike MAE scores half-hours above each market's training P99, which is a different target from detecting negative margins.

Run `python -m experiments.adaptive_scarcity_gate --device cuda --prepare-folds` from `price_forecasting` with the archived October AdaLN run in `outputs/calendar_only/adaln_only`. Use `--october-run` to supply another location for that archived run. [All-market October metrics](../outputs/scarcity_gate/comparison/october_metrics.csv), [September selection](../outputs/scarcity_gate/comparison/september_selection.csv), and [October scarcity waveforms](../outputs/scarcity_gate/comparison/spike_waveforms.png).
