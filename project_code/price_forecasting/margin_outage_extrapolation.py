"""Backtest a train-calibrated outage extrapolation on the saved margin TCN.

The TCN handles the range seen during fitting. Beyond the largest training
outage, a train-only supply-versus-outage slope extrapolates the margin in MW.
This experiment does not modify the established model or its November output.
"""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import yaml

from dataset_preprocessing import PRICE_COLUMNS
from margin_expert import (HERE, MARGIN_CSV, WIDE_CSV, adjust_prices,
                           predict_margin_tcn, read_margins)
from train import TCNPriceForecaster, make_dataloaders


def main() -> None:
    out = HERE / "outputs" / "margin_outage_extrapolation"
    base = HERE / "outputs" / "split_2p5m_0p5m"
    margin_base = HERE / "outputs" / "margin_tcn_expert_2p5m"
    out.mkdir(parents=True, exist_ok=True)
    loaders, scales = make_dataloaders()
    train_indices = loaders["train"].dataset.indices
    raw = pd.read_csv(WIDE_CSV)
    clearing = pd.read_csv(MARGIN_CSV, usecols=["period_sgt", "net_demand_mw",
                                                "raw_capacity_margin_mw"])
    if not pd.to_datetime(raw.period_sgt, utc=True).equals(
            pd.to_datetime(clearing.period_sgt, utc=True)):
        raise ValueError("Forecast and clearing rows are not aligned")

    outage_col = "known_outage_mw_at_issue_2h"
    outage = raw[outage_col].to_numpy(dtype=float)
    max_train_outage = float(outage[train_indices].max())
    realized_supply = (clearing.net_demand_mw + clearing.raw_capacity_margin_mw).to_numpy()
    supply_slope = float(np.polyfit(outage[train_indices],
                                    realized_supply[train_indices], 1)[0])

    x = loaders["train"].dataset.features.numpy().copy()
    for column in ("known_outage_mw_at_issue_3h", outage_col):
        j = scales["input_columns"].index(column)
        train_max = float(raw[column].to_numpy()[train_indices].max())
        limit = (train_max - scales["x_median"][j]) / scales["x_scale"][j]
        x[:, j] = np.minimum(x[:, j], limit)

    config = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    n_features = len(scales["input_columns"])
    model = TCNPriceForecaster(n_features, n_features, n_outputs=1, **{
        key: value for key, value in config["model"].items() if key != "name"
    })
    model.load_state_dict(torch.load(margin_base / "margin_tcn_best.pt",
                                     map_location="cpu", weights_only=True))
    settings = json.loads((margin_base / "backtest_settings.json").read_text(encoding="utf-8"))
    center, width = settings["margin_center"], settings["margin_width"]
    severe = np.array([settings["scarcity_expert_training_medians_sgd_mwh"][name]
                       for name in PRICE_COLUMNS])
    train_prices = scales["inverse_prices"](
        loaders["train"].dataset.targets[train_indices].numpy())
    thresholds = np.percentile(train_prices, 99, axis=0)
    true_margin = read_margins()
    metrics = []
    for split in ("valid", "test"):
        dataset = loaders[split].dataset
        idx = dataset.indices
        baseline = pd.read_csv(base / f"{split}_predictions.csv")
        if not pd.to_datetime(baseline.period_sgt, utc=True).equals(
                pd.to_datetime(dataset.target_periods, utc=True)):
            raise ValueError("Price predictions are not aligned")
        tcn_margin = predict_margin_tcn(model, x, idx, dataset.window, center, width)
        excess_outage = np.maximum(0.0, outage[idx] - max_train_outage)
        predicted_margin = tcn_margin + supply_slope * excess_outage
        actual = baseline[[f"actual_{name}" for name in PRICE_COLUMNS]].to_numpy()
        original = baseline[[f"predicted_{name}" for name in PRICE_COLUMNS]].to_numpy()
        adjusted, triggered = adjust_prices(original, predicted_margin, severe)
        result = pd.DataFrame({"period_sgt": baseline.period_sgt,
                               "predicted_capacity_margin_mw": predicted_margin,
                               "margin_expert_activated": triggered,
                               "outage_excess_mw": excess_outage})
        for k, name in enumerate(PRICE_COLUMNS):
            result[f"actual_{name}"] = actual[:, k]
            result[f"baseline_{name}"] = original[:, k]
            result[f"predicted_{name}"] = adjusted[:, k]
            spike = actual[:, k] >= thresholds[k]
            for method, estimate in (("TCN", original[:, k]),
                                     ("TCN_plus_margin", adjusted[:, k])):
                error = np.abs(estimate - actual[:, k])
                metrics.append({"split": split, "method": method, "market": name,
                                "n": len(idx), "mae_sgd_mwh": error.mean(),
                                "rmse_sgd_mwh": np.sqrt(np.mean((estimate - actual[:, k])**2)),
                                "train_p99_threshold": thresholds[k],
                                "spike_n": int(spike.sum()),
                                "spike_mae_sgd_mwh": error[spike].mean() if spike.any() else np.nan,
                                "margin_mae_mw": np.abs(predicted_margin - true_margin[idx]).mean(),
                                "activated_n": int(triggered.sum()),
                                "activated_true_negative_margin_n": int((triggered & (true_margin[idx] < 0)).sum()),
                                "activated_nonnegative_margin_n": int((triggered & (true_margin[idx] >= 0)).sum())})
        result.to_csv(out / f"{split}_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    (out / "settings.json").write_text(json.dumps({
        "source_margin_run": str(margin_base),
        "max_train_outage_mw": max_train_outage,
        "train_supply_outage_slope_mw_per_mw": supply_slope,
        "training_last_period": scales["training_last_period"],
        "test_is_retrospective": True,
    }, indent=2), encoding="utf-8")
    subprocess.run([sys.executable, str(HERE / "plot_results.py"), str(out),
                    "margin_expert"], check=True)
    print(f"Saved outage extrapolation to {out}")


if __name__ == "__main__":
    main()
