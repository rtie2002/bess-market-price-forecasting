# BESS Market Price Forecasting

Research code and experiment design for the EMA Battery Energy Storage System (BESS) Bidding Algorithm Hackathon.

The price-forecasting module predicts four 30-minute synthetic market-clearing prices:

- Energy
- Primary Reserve
- Contingency Reserve
- Regulation

The project uses only information available before the relevant trading period: pre-dispatch load and solar forecasts, known outages, and calendar variables. The experiment design also defines a separately audited extension using delayed historical generation offer stacks.

## Repository contents

```text
project_code/
  data_visualization/price_visualization.py  Desktop explorer for prices and features
  price_forecasting/EXPERIMENT_PLAN.md       Full experiment protocol and model design
  price_forecasting/run_baselines.py         Leakage-safe four-market baseline runner
  price_forecasting/run_spike_models.py      Scarcity and price-spike model comparison
  price_forecasting/EXPERIMENT_LOG.md        Protocol and result-change log
literature review/
  电价预测文献导航_四市场与可用特征.md          Curated literature guide
BESS竞赛数据说明.md                            Data and competition explanation (Chinese)
```

## Local data setup

The competition CSV files, official PDFs, Excel template, article PDFs, temporary renders, model checkpoints, and generated outputs are deliberately excluded from Git. They may be restricted competition material, large, or both.

Keep the official files in this local layout before running the tools:

```text
BESS/
  (Part 1) Phase_1_Competition_Training_Datasets/
  (Part 2) Phase_1_Competition_Training_Datasets/
  Phase_1_Competition_Test_Dataset/
```

Install the current viewer dependencies with:

```powershell
python -m pip install -r requirements.txt
```

Then run:

```powershell
python project_code/data_visualization/price_visualization.py
```

## Research protocol

Read [`EXPERIMENT_PLAN.md`](project_code/price_forecasting/EXPERIMENT_PLAN.md) before implementing models. Its core rules are:

1. Use a fixed, auditable prediction time: initially `lead_hours = 2.0`.
2. Keep every input limited to information published by the prediction time.
3. Select models with 7→8 and 7–8→9 month development backtests.
4. Report October as a retrospective comparison. Earlier experiments already inspected this month.
5. Refit on labels available by the first November decision and generate 1,440 four-market predictions.

## Status

The active forecasting pipeline is documented in [PIPELINE.md](project_code/price_forecasting/PIPELINE.md). Earlier runners remain available to reproduce the first two experiments.

```powershell
python project_code/price_forecasting/train.py --output project_code/price_forecasting/outputs/pipeline_v2
```

The run writes the model, four-market metrics, leakage audit, charts and November forecasts to the output directory. See the [experiment log](project_code/price_forecasting/EXPERIMENT_LOG.md) for measured results.
