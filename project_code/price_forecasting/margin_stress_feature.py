"""Test an explicit forecast net demand + known outage input for the margin TCN.

The new feature is available two hours before the target. Scaling and model
fitting use only the original chronological training fold. This experiment
reports October backtest results; it does not change November submissions.
"""

import json
import subprocess
import sys

import numpy as np
import pandas as pd

from dataset_preprocessing import PRICE_COLUMNS
from margin_expert import (HERE, WIDE_CSV, adjust_prices, fit_margin_tcn,
                           predict_margin_tcn, read_margins)
from train import PriceWindows, make_dataloaders


def main() -> None:
    base = HERE / "outputs" / "split_2p5m_0p5m"
    out = HERE / "outputs" / "margin_stress_feature"
    out.mkdir(parents=True, exist_ok=True)
    loaders, scales = make_dataloaders()
    reference = loaders["train"].dataset
    training_indices = reference.indices
    raw = pd.read_csv(WIDE_CSV)
    time = pd.to_datetime(raw.period_sgt, utc=True).dt.tz_convert("Asia/Singapore")
    stress = (raw.forecast_load_mw_2h - raw.forecast_solar_mw_2h
              + raw.known_outage_mw_at_issue_2h).to_numpy(dtype=float)
    fit_stress = stress[:training_indices[-1] + 1]
    center = float(np.median(fit_stress))
    scale = float(np.percentile(fit_stress, 75) - np.percentile(fit_stress, 25))
    x = np.column_stack((reference.features.numpy(), (stress - center) / scale))
    y = reference.targets.numpy()
    datasets = {split: PriceWindows(x, y, loaders[split].dataset.indices,
                                     reference.window, time)
                for split in ("train", "valid", "test")}
    margin = read_margins()
    model, margin_center, margin_width, best_epoch = fit_margin_tcn(
        datasets["train"], margin, datasets["valid"], out)
    severe = np.median(scales["inverse_prices"](y[training_indices])[
        margin[training_indices] < 0], axis=0)
    thresholds = np.percentile(scales["inverse_prices"](y[training_indices]),
                               99, axis=0)
    metrics = []
    for split in ("valid", "test"):
        dataset = datasets[split]
        idx = dataset.indices
        baseline = pd.read_csv(base / f"{split}_predictions.csv")
        if not pd.to_datetime(baseline.period_sgt, utc=True).equals(
                pd.to_datetime(dataset.target_periods, utc=True)):
            raise ValueError("Prediction periods differ")
        predicted_margin = predict_margin_tcn(model, x, idx, reference.window,
                                               margin_center, margin_width)
        actual = baseline[[f"actual_{name}" for name in PRICE_COLUMNS]].to_numpy()
        original = baseline[[f"predicted_{name}" for name in PRICE_COLUMNS]].to_numpy()
        adjusted, triggered = adjust_prices(original, predicted_margin, severe)
        result = pd.DataFrame({"period_sgt": baseline.period_sgt,
                               "predicted_capacity_margin_mw": predicted_margin,
                               "margin_expert_activated": triggered})
        for k, name in enumerate(PRICE_COLUMNS):
            result[f"actual_{name}"] = actual[:, k]
            result[f"baseline_{name}"] = original[:, k]
            result[f"predicted_{name}"] = adjusted[:, k]
            spike = actual[:, k] >= thresholds[k]
            for method, estimate in (("TCN", original[:, k]),
                                     ("TCN_plus_margin", adjusted[:, k])):
                residual = estimate - actual[:, k]
                error = np.abs(residual)
                metrics.append({"split": split, "method": method, "market": name,
                                "n": len(idx), "mae_sgd_mwh": error.mean(),
                                "rmse_sgd_mwh": np.sqrt(np.mean(residual**2)),
                                "train_p99_threshold": thresholds[k],
                                "spike_n": int(spike.sum()),
                                "spike_mae_sgd_mwh": error[spike].mean() if spike.any() else np.nan,
                                "margin_mae_mw": np.abs(predicted_margin - margin[idx]).mean(),
                                "activated_n": int(triggered.sum()),
                                "activated_true_negative_margin_n": int((triggered & (margin[idx] < 0)).sum()),
                                "activated_nonnegative_margin_n": int((triggered & (margin[idx] >= 0)).sum())})
        result.to_csv(out / f"{split}_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    (out / "settings.json").write_text(json.dumps({
        "added_feature": "forecast_net_demand_mw_2h + known_outage_mw_at_issue_2h",
        "feature_center": center, "feature_scale": scale,
        "best_epoch": best_epoch, "margin_center": margin_center,
        "margin_width": margin_width,
        "training_last_period": scales["training_last_period"],
    }, indent=2), encoding="utf-8")
    subprocess.run([sys.executable, str(HERE / "plot_results.py"), str(out),
                    "margin_expert"], check=True)
    print(f"Saved stress feature experiment to {out}")


if __name__ == "__main__":
    main()
