# Two-stage four-market price forecaster: architecture, data flow, and results

> Historical experiment. The separate-model training scripts were removed from the active project. To reproduce the old commands, use Git revision `a8688ec`. The current entry point is [run_forecast.py](../run_forecast.py).

> This document explains the **implemented** system in [`train.py`](https://github.com/rtie2002/bess-market-price-forecasting/blob/a8688ec/project_code/price_forecasting/train.py), [`margin_expert.py`](https://github.com/rtie2002/bess-market-price-forecasting/blob/a8688ec/project_code/price_forecasting/margin_expert.py), and [`models/tcn.py`](../models/tcn.py). The supplied market data are synthetic. The reported October results are retrospective experiments, not verified November performance. [Chinese version](TWO_STAGE_MODEL_EXPLAINED_ZH.md).

## 0. The idea in one paragraph

The first temporal convolutional network (TCN) directly predicts the four market prices: **Energy, Primary, Contingency, and Regulation**. A **separate** TCN predicts the target period's capacity margin from the same information available before the decision. When the *predicted* margin is below 0 MW, a scarcity expert replaces all four baseline price forecasts with the four median prices observed in the **training period's negative-margin examples**. Otherwise, the original four-price forecasts pass through unchanged.

“Two-stage” means **baseline price forecasting followed by a scarcity decision and price correction**. It does not mean predicting load first: the competition already supplies load and solar forecasts. It also does not mean feeding the *realized* capacity margin into the model at prediction time.

---

## 1. Task, outputs, and the meaning of capacity margin

For every 30-minute target period $t$, the forecasting module produces a four-component vector:

$$
\hat{\mathbf p}_t = [\hat p_{E,t},\hat p_{P,t},\hat p_{C,t},\hat p_{R,t}].
$$

The components correspond to Energy, Primary, Contingency, and Regulation. The CSV prices use the dataset's **S$/MWh equivalent** units. These forecasts are intended as inputs to the separate BESS bidding algorithm; this price CSV is not itself the final bidding submission.

The model makes its decision **two hours before** the target period. For example, a prediction for **17:30 SGT on 12 October 2026** must use information available by **15:30 SGT**.

| Quantity | Meaning here | Available for the target before its decision? |
| --- | --- | --- |
| Forecast load | Expected future electricity use, MW | Yes, from an issued forecast version |
| Forecast solar | Expected future solar generation, MW | Yes, from an issued forecast version |
| Known outage | Generator outage MW known when a forecast was issued | Yes, from an issued forecast version |
| Forecast net demand | Forecast load minus forecast solar | Yes; computed from available forecasts |
| Realized clearing prices | The four prices being predicted | No; these are training/evaluation labels |
| `raw_capacity_margin_mw` | Post-clearing capacity-margin field | No; an auxiliary training/evaluation label only |

Think of capacity margin as **remaining supply headroom**, measured in MW. A power system must serve demand and maintain operating reserves for reliability; [EMA describes both requirements](https://www.ema.gov.sg/regulations-licences/regulations/market-operations/market-activities). For intuition only, imagine 100 MW available, 90 MW used by customers, and a desired 20 MW reserve. The customers are supplied, but only 10 MW remains for reserve: a 10 MW reserve shortfall. **A negative margin need not mean customers lost power.** This is an illustration, **not** the verified formula for the competition field.

The synthetic data make this distinction concrete. At **00:00 on 1 July**, `raw_capacity_margin_mw` is **+1,962.434 MW**, `unserved_energy_mw` and `unmet_primary_mw` are both zero, and Primary costs **2.96 S$/MWh equivalent**. At **13:00 on 9 July**, the raw margin is **−69.307 MW** and unmet Primary is **69.307 MW**, while **unserved energy remains zero**; Primary costs **750 S$/MWh equivalent**. Thus this dataset's negative margin coincides with a reserve shortage and high price in that example, not a customer blackout.

The exact calculation of `raw_capacity_margin_mw` has **not** been established from the competition documents; it must not be equated with EMA's annual reserve-margin statistic. The model treats it as an empirical auxiliary target. Only **six negative-margin half-hours** fall in the current training fold through 15 September; the complete July–October price file contains **32**. The margin TCN predicts this target from pre-decision inputs, and only its *predicted* sign controls the price switch. This association is not a universal electricity-market law.

---

## 2. Complete left-to-right prediction flow

```mermaid
flowchart LR
    A[Issued 3h and 2h<br/>pre-dispatch forecasts] --> B[Build 12 known features<br/>for each half-hour]
    B --> C[Past 48 feature rows<br/>plus current target features]
    C --> D[Independent four-head<br/>price TCN]
    C --> E[Independent one-head<br/>margin TCN]
    D --> F[Four baseline prices]
    E --> G[Predicted margin in MW]
    G --> H{Margin below 0 MW?}
    H -- No --> I[Four-price selector]
    H -- Yes --> J[Use four training-scarcity<br/>price medians]
    F --> I
    J --> I
    I --> K[Final four-price forecast]
```

The two TCNs share an **architecture and input design**, but they have **separate parameters and checkpoints**. The second TCN's realized margin target is used only in training. Validation, October, and November predictions use its **predicted** margin.

Let $\hat{\mathbf p}^{\mathrm{base}}_t$ be the first model's four forecasts, $\hat m_t$ the second model's predicted margin in MW, and $\mathbf q$ the four training-scarcity price medians. The implemented rule is:

$$
\hat{\mathbf p}_t =
\begin{cases}
\mathbf q, & \hat m_t < 0\ \mathrm{MW},\\
\hat{\mathbf p}^{\mathrm{base}}_t, & \hat m_t \ge 0\ \mathrm{MW}.
\end{cases}
$$

This is a **hard switch**. It replaces all four prices together; it does not interpolate continuously with the margin, estimate a calibrated spike probability, or feed $\hat m_t$ back into the price TCN.

---

## 3. Data files and what actually enters the models

### 3.1 Sources

| File | Role |
| --- | --- |
| `(Part 1) Phase_1_Competition_Training_Datasets/training_pre_dispatch_forecasts.csv` | Issued load, solar, and known-outage forecasts for training, September validation, and October backtesting |
| `(Part 1) Phase_1_Competition_Training_Datasets/training_market_clearing_prices.csv` | Four realized price labels and the realized margin label |
| `Phase_1_Competition_Test_Dataset/november_pre_dispatch_forecasts.csv` | Unlabeled November inputs |
| `project_code/price_forecasting/dataset/training_forecasts_wide_with_prices.csv` | Generated inspection table: one target half-hour per row, with all forecast vintages and the four price labels |

The current two-stage model does **not** use the delayed offer-stack files. Those files might support a future supply-side experiment, but they cannot be credited for the results described here.

### 3.2 Why only the 3-hour and 2-hour forecast versions?

Each target period has four forecast vintages: 3 h, 2 h, 1 h, and 0.5 h before delivery. At a **2-hour** decision lead, the 3 h and 2 h vintages are available; the other two arrive too late.

| Vintage for a 17:30 target | Issue time | Available at the 15:30 decision? |
| --- | --- | --- |
| 3 h | 14:30 | Yes |
| 2 h | 15:30 | Yes |
| 1 h | 16:30 | No |
| 0.5 h | 17:00 | No |

The saved wide CSV still contains all four versions for inspection. `make_dataloaders()` applies the decision-time rule and selects **only** the 3 h and 2 h versions as model X. Saving a column in a CSV does not mean the network is allowed to read it.

### 3.3 The 12 features at each half-hour

| Group | Input columns | Count | Why included |
| --- | --- | ---: | --- |
| Load forecast | `forecast_load_mw_3h`, `forecast_load_mw_2h` | 2 | Demand level and forecast update |
| Solar forecast | `forecast_solar_mw_3h`, `forecast_solar_mw_2h` | 2 | Expected solar supply and update |
| Known outage | `known_outage_mw_at_issue_3h`, `known_outage_mw_at_issue_2h` | 2 | Supply capacity known to be unavailable |
| Forecast net demand | `forecast_net_demand_mw = forecast_load_mw_2h - forecast_solar_mw_2h` | 1 | Latest available demand-minus-solar signal |
| Time of day | `hour_sin`, `hour_cos` | 2 | Daily cycle without a discontinuity at midnight |
| Day of week | `dow_sin`, `dow_cos` | 2 | Weekly cycle without a Sunday-to-Monday jump |
| Weekend | `is_weekend` | 1 | Saturday/Sunday indicator |

There are **12 input values per half-hour**. `period_sgt` is used for chronological alignment and calendar construction, not as a numerical model input. Forecast net demand is derived from two existing forecasts; it is not a new observation.

The input whitelist excludes `synthetic_actual_load_mw`, `synthetic_actual_solar_mw`, realized system load or solar, realized prices, realized capacity margin, and the target's late 1 h/0.5 h vintages. Realized prices and margin appear only as training/evaluation **targets**.

---

## 4. Sliding windows and tensor shapes

For target row $i$, `PriceWindows` assembles `features[i - 48:i]` and `features[i]`. Thus the 48 historical rows **exclude** the target row, which is supplied separately as `current`.

| Tensor | Shape for batch size $B$ | Meaning |
| --- | --- | --- |
| `history` | `[B, 48, 12]` | Previous 48 half-hour forecast-feature rows: 24 hours |
| `current` | `[B, 12]` | The target half-hour's available forecast features |
| Price training target | `[B, 4]` | Transformed realized prices for the target |
| Margin training target | `[B, 1]` | Scaled realized capacity margin for the target |

The window advances by **one half-hour** for the next training sample. This resembles the window-by-window method used in NILM, but the window contains **issued forecast features**, not a waveform containing future target prices. There is no autoregressive feedback from yesterday's model prediction into today's input. No realized price lag is currently used, which also avoids depending on an unknown November price-publication schedule.

For the 17:30 example, even the most recent historical target row has a 2 h forecast issued before the 15:30 decision. The 48-row history and the current target features are therefore available at the decision under the dataset's issue-time convention.

---

## 5. Exact model architecture

### Before and after the change

![Before and after architecture of the four-market price forecaster](../figures/architecture_before_after.png)

[Download the editable vector version](../figures/architecture_before_after.svg).

The **before** row is the original direct four-price TCN. The **after** row keeps that price network and adds a second, independently trained TCN for capacity margin. Both networks read the same decision-time input, but neither passes its hidden state to the other. The margin prediction controls a final selector: negative predicted margin chooses four **training-only scarcity medians**; nonnegative predicted margin retains the original four prices. The dashed arrow in the figure represents a statistic fitted from historical labels, not a target-time input.

### 5.1 Shared design, independent weights

Both models instantiate `TCNPriceForecaster` with the same causal history encoder. The price instance has **four** separate output heads; the margin instance has **one** output head. They do **not** share trained weights.

| Setting | Value | Interpretation |
| --- | ---: | --- |
| History length | 48 half-hours | 24 h of issued feature history |
| History/current feature width | 12 / 12 | Same feature set for each time point |
| TCN channels | 32 | Encoded history width |
| Causal residual blocks | 4 | Each contains two causal 1-D convolutions |
| Dilation by block | 1, 2, 4, 8 | Increases temporal coverage |
| Convolution kernel size | 3 | Three time positions per convolution |
| Dropout | 0.1 | After each convolution activation |
| Head hidden width | 16 | Each head is `44 → 16 → 1` |

One `CausalBlock` follows this structure:

```text
Input ───────────────────────────────┐
  │                                  │ residual/skip path
  └→ left padding → causal Conv1d → ReLU → Dropout
                   → left padding → causal Conv1d → ReLU → Dropout
                   → add residual/skip path → ReLU → output
```

When the block changes the channel count, the skip path uses a $1\times1$ convolution. Left padding prevents a convolution at a historical position from seeing later positions. With two kernel-3 convolutions at each of dilations 1, 2, 4, and 8, the theoretical receptive field is

$$
1 + 2(3-1)(1+2+4+8) = 61\text{ half-hour positions}.
$$

Because the supplied history has only **48** positions, the last encoded position can cover the whole supplied day; positions beyond that input are left-side zero padding. The present code has **no Batch Normalization**, attention, LSTM, or GRU.

### 5.2 Left-to-right tensor flow

```mermaid
flowchart LR
    H[Historical X<br/>B × 48 × 12] --> P1[Price TCN encoder<br/>B × 32 × 48]
    H --> M1[Separate margin TCN encoder<br/>B × 32 × 48]
    N[Current target X<br/>B × 12] --> P2[Concat last price state<br/>32 + 12 = 44]
    N --> M2[Concat last margin state<br/>32 + 12 = 44]
    P1 --> P2
    M1 --> M2
    P2 --> P3[Four independent heads<br/>each 44 → 16 → 1]
    M2 --> M3[One margin head<br/>44 → 16 → 1]
    P3 --> PO[Four normalized prices<br/>B × 4]
    M3 --> MO[One scaled margin<br/>B × 1]
```

Inside each instance, `history` is transposed from `[B, 48, 12]` to `[B, 12, 48]`. The TCN produces `[B, 32, 48]`; the code takes its last temporal state `[B, 32]`, concatenates `current` `[B, 12]`, then applies the heads to `[B, 44]`. The price instance has about **26,276 parameters**; the margin instance about **24,065**.

### 5.3 Why a separate margin model?

The ordinary daily price pattern occurs many times, while true shortage events are scarce. A loss calculated over all price periods can learn normal behavior well and still miss a rare high-price regime. Realized margin supplies a continuous supervision target at every training half-hour: the model can learn how close the system is to shortage even from positive-margin periods. The margin prediction then controls the price expert.

This is an **auxiliary-target model followed by an expert switch**. It is not a jointly trained five-head TCN, and margin is not a fifth market price.

### 5.4 Which paper does this method come from?

**No single paper contains the exact implemented system.** The following papers support different design choices; the margin threshold and four-median selector are our project-specific experiment, not a reproduction of any of them.

| Component of our system | Closest published support | What the paper actually does |
| --- | --- | --- |
| Causal, dilated, residual TCN sequence encoder | [Bai, Kolter & Koltun (2018)](https://arxiv.org/abs/1803.01271) | Studies TCNs as general sequence models; does not propose our electricity-price switch. |
| TCN applied to electricity price forecasting with historical and future exogenous inputs | [Shi & Wang (2024), *International Journal of Electrical Power & Energy Systems*](https://www.sciencedirect.com/science/article/pii/S0142061524003983) | Proposes a heteroscedastic encoder–decoder TCN for day-ahead prices; its architecture and output uncertainty differ from ours. |
| A staged route to an electricity price forecast | [Luo & Weng (2019), *Applied Energy*](https://doi.org/10.1016/j.apenergy.2019.03.129) | First forecasts generation, then maps forecast generation to price. Our two models instead run in parallel, and the second prediction selects a price regime. |
| System tightness as information about extreme price occurrence | [Liu et al. (2022), *Energy*](https://doi.org/10.1016/j.energy.2022.123417) | Uses reserve capacity and other market factors in logistic regression for extreme-price *occurrence*. It does not predict this competition's `raw_capacity_margin_mw` or replace prices with medians. |
| Chronological, out-of-sample electricity-price evaluation | [Lago et al. (2021), *Applied Energy*](https://doi.org/10.1016/j.apenergy.2021.116983) | Provides forecasting benchmarks and evaluation guidance; it is not the source of our price selector. |

Our **implemented addition** is specifically: fit a separate margin TCN on historical realized margin; compute four price medians only from negative-margin training periods; at inference use the *predicted* margin's zero crossing to choose between those medians and the unchanged price TCN output. The zero cutoff has an interpretable scarcity meaning, but the exact label definition and its transfer to new periods remain empirical questions. We should describe this as an **adapted experimental method**, not claim that a cited paper proposed the complete architecture or that its research novelty is established.

---

## 6. Three different transformations: inputs, prices, and margin

All transformation constants are fitted on **training data only** for the October backtest.

### Inputs $X$

For input feature $j$:

$$
x'_{t,j} = \frac{x_{t,j}-\operatorname{median}_{\mathrm{train}}(x_j)}{\operatorname{IQR}_{\mathrm{train}}(x_j)},
\qquad \operatorname{IQR}=Q_{75}-Q_{25}.
$$

If a sparse outage column has zero training IQR, the code uses its training standard deviation instead. If the weekend flag has zero IQR, its scale is 1. Any remaining zero scale also becomes 1. September and October reuse the training constants. The separate November refit recomputes constants from labels/features available by its first decision.

### Four price targets $Y$

The price model fits a separate training median $a_k$ and IQR $b_k$ for each market $k$:

$$
z_{t,k}=\operatorname{asinh}\!\left(\frac{p_{t,k}-a_k}{b_k}\right),
\qquad
\hat p_{t,k}=a_k+b_k\sinh(\hat z_{t,k}).
$$

The TCN learns the transformed $z$, while exported predictions and MAE use prices converted back to **S$/MWh equivalent**. `asinh` compresses extremely large positive and negative deviations; it also makes extreme price amplitudes less dominant in the training loss.

### Auxiliary margin target $m$

The margin TCN uses training-median/IQR scaling **without `asinh`**:

$$
m'_t=\frac{m_t-c}{d},\quad
c=\operatorname{median}_{\mathrm{train}}(m),\quad
d=\operatorname{IQR}_{\mathrm{train}}(m),\quad
\hat m_t=c+d\hat m'_t.
$$

For the July–15 September backtest fit, $c\approx1850.40$ MW and $d\approx533.02$ MW. The switch is evaluated **after inverse scaling**, so its threshold is **0 MW in physical units**, not zero on the transformed scale.

---

## 7. Training and chronological evaluation

```mermaid
flowchart LR
    A[Official July–October files] --> B[Align forecasts,<br/>prices, and margin]
    B --> C[Train through 15 September]
    C --> P[Fit four-price TCN]
    C --> M[Fit one-output margin TCN]
    C --> Q[Compute four scarcity medians]
    P --> V[Select price epoch<br/>on September validation]
    M --> W[Select margin epoch<br/>on September validation]
    V --> O[Freeze both models<br/>and backtest October]
    W --> O
    Q --> O
    O --> R[Separate refit using history<br/>available before November]
    R --> N[Predict 1,440<br/>unlabeled November periods]
```

October realized labels are read for **retrospective scoring**, not for the October model fit or its September epoch selection. Once October has become historical, its eligible labels can enter a **separate** November refit.

### 7.1 Backtest split

| Period | Purpose | Model samples |
| --- | --- | ---: |
| July through 15 September 21:30 SGT | Fit both TCNs, their scalers, and the scarcity medians | 3,644 |
| 16–30 September, ending at the first October decision cutoff | Choose the best epochs and check ordinary-period behavior | 716 |
| 1–31 October | Retrospective test after model selection | 1,488 |

The first 48 half-hours supply history but have no training target. A few periods immediately before validation and October are excluded as labels because their 30-minute delivery would end after the next split's first 2-hour-ahead decision. Their issued forecast features can still be historical X.

### 7.2 Optimization and model selection

Both TCNs use AdamW, learning rate **0.001**, weight decay **0.0001**, batch size **64**, at most **80 epochs**, and Huber loss with `delta=1.0`. Training samples are shuffled within the training fold; validation is evaluated in chronological order. Early stopping waits **10** epochs without validation improvement.

The four-price model chooses its checkpoint using September **transformed-price Huber loss**. The margin model independently chooses its checkpoint using September **scaled-margin Huber loss**. The local CPU backtest selected price epoch **24** and margin epoch **34**. The margin model's epoch is **not** selected using October price MAE.

### 7.3 How the scarcity expert is fitted

The expert is a training statistic, not another neural network. Take the six **training-fold** periods with realized `raw_capacity_margin_mw < 0`, then find the median price of each market:

| Market | Training scarcity median, approximately S$/MWh equivalent |
| --- | ---: |
| Energy | 1477.38 |
| Primary | 750.00 |
| Contingency | 765.06 |
| Regulation | 773.85 |

These four values are fixed during the September/October backtest. They are not taken from October and are not recomputed for each target period. If $\hat m_t < 0$ MW, **all four** baseline prices are replaced by these medians.

### 7.4 Why the margin label is not an input leak

Realized margin is read to train the margin TCN, identify the six historical scarcity examples, and evaluate margin error/detection retrospectively. The actual switch for a September, October, or November target uses only **predicted** margin from pre-decision X. Reading the realized margin at the target time to decide whether to switch would be leakage; the implemented inference path does not do that.

---

## 8. A real example: 17:30 on 12 October

The decision is made at **15:30 SGT** using the target's 3 h and 2 h forecast versions, calendar information, and the previous 48 half-hours of issued forecast features. The margin TCN predicts about **−346.71 MW**, so the scarcity expert activates. The realized prices below are shown **only to explain the retrospective error**:

| Market | Baseline price TCN | Final two-stage prediction | Realized price |
| --- | ---: | ---: | ---: |
| Energy | 1400.71 | **1477.38** | 2058.44 |
| Primary | 12.07 | **750.00** | 750.00 |
| Contingency | 33.26 | **765.06** | 1000.00 |
| Regulation | 48.59 | **773.85** | 1200.00 |

The switch greatly reduces the reserve-price errors, but it **does not learn the new October 1000/1200 Contingency/Regulation levels** from six lower-amplitude training events. Energy is still substantially below the realized price.

A failure example occurs earlier the same day at **14:00**: the realized prices are already high, but predicted margin is still **+167.32 MW**, so the expert does not activate. Baseline Primary remains about **6.75** while realized Primary is **750**. The hard switch can also worsen an individual period when the baseline happens to be closer than the fixed expert median. Monthly average improvement must be read alongside these failures.

---

## 9. Results, event detection, and limits

### 9.1 Price MAE in S$/MWh equivalent

| Market | September baseline → two-stage | October baseline | October two-stage | October reduction |
| --- | ---: | ---: | ---: | ---: |
| Energy | 15.89 → 15.89 | 29.19 | **22.85** | about 21.7% |
| Primary | 0.17 → 0.17 | 13.11 | **3.66** | about 72.1% |
| Contingency | 0.37 → 0.37 | 16.23 | **6.84** | about 57.9% |
| Regulation | 0.57 → 0.57 | 16.73 | **7.42** | about 55.6% |

For one market, $\mathrm{MAE}=N^{-1}\sum_t |\hat p_t-p_t|$. Report the four markets separately because their normal price scales differ. September prices are unchanged because the margin model activates **zero times** there. That does **not** prove it handles September spikes: the validation period contains no realized negative-margin event.

### 9.2 What exactly was detected?

- September: margin MAE **79.04 MW**; no realized negative-margin periods and no activations.
- October: margin MAE **80.08 MW**; **26** realized negative-margin half-hours, **19** activations, all **19** correctly corresponding to negative margin; **7** missed, **0** false activations.
- “Negative margin” and “price above the training P99” are different event definitions. Therefore **19/26 is not the recall for every market's P99 price spikes**.

| Market | October training-P99 spike MAE: baseline | Two-stage |
| --- | ---: | ---: |
| Energy | 634.16 | **379.33** |
| Primary | 493.98 | **133.59** |
| Contingency | 639.26 | **261.73** |
| Regulation | 652.17 | **277.96** |

The training P99 thresholds now use **training target rows only**. An older reporting line computed the supposed training P99 from the dataset object's full stored label array, which included later labels. That changed the *reported spike threshold and spike MAE*, but did **not** enter model fitting, checkpoint selection, predictions, or overall MAE. Do not directly compare the old and corrected spike MAEs.

### 9.3 Evidence against a broad generalization claim

In rolling forward-event checks, a model trained **before 28 July** missed **3/3** negative-margin intervals on 28 July. A model trained **before 4 September** missed **1/1** interval on 4 September and produced one false activation. It appears much better at the particularly severe October shortage than at smaller earlier events.

October was also examined repeatedly during development. Even though each backtest fit excludes October labels, **human model choices were informed by October behavior**. The October MAE is an exploratory retrospective result, **not** a new independent generalization test. A later unseen labeled month is needed for that claim.

---

## 10. November refit and why its prices are unchanged

After the October backtest, the code independently refits the two models for November:

1. The first target is **1 November 2026, 00:00 SGT**. Its 2-hour-ahead decision is **31 October, 22:00 SGT**.
2. The code assumes a price/margin outcome is available after its 30-minute delivery ends. On that assumption, the latest eligible target label is **31 October, 21:30**. The source CSV gives no actual publication timestamp, so this assumption requires a competition-rule check.
3. The four-price TCN is refitted for **24 epochs**, and the margin TCN for **34 epochs**, as selected in the earlier September validation. No November realized label is used.
4. The four expert medians are also recomputed from historical negative-margin periods eligible before the first November decision. With October now historical, they are approximately **[1743.80, 750.00, 1000.00, 1009.33]**. These values must **not** be inserted into the earlier October backtest.
5. For each of November's **1,440 half-hour targets**, the two models use only the issued 3 h/2 h input versions and produce baseline prices and predicted margin.

The November refit predicts a minimum margin of about **+3.29 MW**. Consequently, **none of the 1,440 November periods activates the expert**. The four final November price columns are **identical to the separately refitted baseline TCN prices**; the two-stage CSV additionally records predicted margin and the activation flag. November has no supplied realized price labels, so **no November MAE or improvement claim is possible**.

One bookkeeping detail: `november_settings.json` reports `training_samples: 5900`, the count of eligible historical **labeled periods**. The margin TCN actually receives **5,852 training windows** because the first 48 periods only supply history. The price TCN's final refit likewise uses 5,852 windows.

---

## 11. Leakage and evaluation audit

| Risk | Current control | Remaining qualification |
| --- | --- | --- |
| A later forecast vintage enters a 2 h decision | Only issued 3 h and 2 h versions enter X; preprocessing checks `issue_time_sgt` | Rebuild the whitelist if lead time changes |
| Realized load/solar enters X | Excluded by the source and model feature whitelists | Check publication times for any new feature |
| Realized target-period margin enters the switch | Switch uses **predicted** margin only | Realized margin is permitted as an earlier training label, not a current input |
| Target price enters X | Prices are labels only; history contains forecast features | No real-price lag is used here |
| Validation/October labels fit backtest scalers or expert | Training indices alone fit scalers, margin model, and scarcity medians | September selects epochs; October is retrospective scoring |
| Too-late October labels enter the first November fit | Label cutoff follows the assumed delivery-end availability rule | Actual publication time is absent from the source |
| Repeated October experimentation | Fitting code still excludes October labels for October predictions | Research selection bias remains; use a fresh evaluation period |

The design also has known modeling limits: **only six negative-margin training examples**, a constant-price expert, an abrupt threshold at 0 MW, no direct extrapolation to unseen higher price levels, and no evaluation yet against the bidding team's **net revenue** objective. Better price MAE does not automatically mean better bids.

---

## 12. Run it and find the files

From the BESS repository root, in a Python environment with PyTorch, NumPy, pandas, PyYAML, scikit-learn, and Matplotlib:

```powershell
python project_code/price_forecasting/margin_expert.py
```

You can also open `margin_expert.py` in VS Code and click Run. It reads the September 16 validation start and both run names from [`config.yaml`](../config.yaml); `split.test_start` fixes the October backtest start. If the saved four-price baseline is absent or uses another split, it runs `train.py` first. Otherwise it reuses that baseline. It then trains the **one-output margin TCN**, combines both models' predictions, evaluates September/October, and exports November. To deliberately retrain the four-price baseline yourself, run `python project_code/price_forecasting/train.py` first. To run the faster Ridge margin control instead:

```powershell
python project_code/price_forecasting/margin_expert.py --margin-model ridge --run-name margin_expert_2p5m
```

To regenerate only the comparison table and all October waveforms from an existing saved run, without retraining either model:

```powershell
python project_code/price_forecasting/plot_results.py project_code/price_forecasting/outputs/margin_tcn_expert_2p5m margin_expert
```

| File or folder | Contents |
| --- | --- |
| `outputs/split_2p5m_0p5m/best_model.pt` | Four-price TCN checkpoint used for October backtesting |
| `outputs/split_2p5m_0p5m/valid_predictions.csv`, `test_predictions.csv` | Baseline validation/October predictions and realized prices |
| `outputs/split_2p5m_0p5m/november_predictions.csv` | Separately refitted baseline November prices |
| `outputs/margin_tcn_expert_2p5m/margin_tcn_best.pt` | October backtest margin TCN checkpoint |
| `outputs/margin_tcn_expert_2p5m/margin_tcn_november.pt` | November-refit margin TCN checkpoint |
| `outputs/margin_tcn_expert_2p5m/metrics.csv` | Four-market baseline/two-stage MAE, RMSE, bias, training-P99 spike MAE, margin MAE, activations, and false activations |
| `outputs/margin_tcn_expert_2p5m/test_predictions.csv` | Every October target's predicted margin, switch flag, realized prices, baseline prices, and final prices |
| `outputs/margin_tcn_expert_2p5m/november_predictions.csv` | 1,440 final price vectors plus predicted margin and activation flag; no realized prices |
| `outputs/margin_tcn_expert_2p5m/margin_tcn_loss.png` | Margin-model training and September validation loss |
| `outputs/margin_tcn_expert_2p5m/october_metrics_comparison.png` | October table with MAE, RMSE, and training-P99 spike MAE for both TCN and margin expert in all four markets |
| `outputs/margin_tcn_expert_2p5m/waveforms/` | Overall October overlay, all 31 days in `daily/`, all five Monday–Sunday weeks in `weekly/`, plus highlighted spike plots |
| [`PRICE_MODEL_IMPROVEMENT_LOG.md`](PRICE_MODEL_IMPROVEMENT_LOG.md) | Successful/failed experiments, forward-event checks, and leakage audit |

The repository ignores generated `outputs/`. On another machine, `git pull` retrieves the **code and this manual**, while the CSVs, checkpoints, and PNGs must be regenerated on a machine that has the official data.

---

## 13. Five points to remember

1. **The final forecasting task still has four outputs.** Margin is an auxiliary target used to recognize scarcity.
2. **There are two independently trained TCNs.** One predicts four prices; the other predicts margin and controls a four-price expert switch.
3. **Inference uses only information issued before the decision.** The realized target margin, target prices, and late 1 h/0.5 h vintages are not target-time inputs.
4. **October retrospective MAE improved for all four markets, but not every spike was solved.** The model missed 7/26 negative-margin intervals and smaller forward-held-out events.
5. **No November expert switch occurred.** November prices currently equal the baseline TCN's final refit and have no supplied realized labels for evaluation.
