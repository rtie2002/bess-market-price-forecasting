"""Two-stage reserve-price experiment using a predicted capacity margin.

Run after ``train.py`` has produced the TCN baseline. Actual capacity margin
is used only as a training target and for retrospective evaluation; every
validation, October, and November decision uses a margin predicted from X.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from dataset_preprocessing import PRICE_COLUMNS, lead_tag
from train import HERE, WIDE_CSV, make_dataloaders, make_november_inputs


MARGIN_CSV = (HERE.parents[1] / "(Part 1) Phase_1_Competition_Training_Datasets"
              / "training_market_clearing_prices.csv")


def read_margins() -> np.ndarray:
    """Align the auxiliary training target to the saved wide CSV by period."""
    wide_time = pd.to_datetime(pd.read_csv(WIDE_CSV, usecols=["period_sgt"])["period_sgt"], utc=True)
    source = pd.read_csv(MARGIN_CSV, usecols=["period_sgt", "raw_capacity_margin_mw"])
    source["period_sgt"] = pd.to_datetime(source["period_sgt"], utc=True)
    source = source.sort_values("period_sgt").reset_index(drop=True)
    if not source["period_sgt"].eq(wide_time.reset_index(drop=True)).all():
        raise ValueError("Capacity margin and wide forecasts are not aligned")
    return source["raw_capacity_margin_mw"].to_numpy(dtype=float)


def adjust_prices(base: np.ndarray, predicted_margin: np.ndarray,
                  severe_prices: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Use training-event reserve prices only where predicted margin is negative."""
    adjusted = base.copy()
    triggered = predicted_margin < 0.0
    adjusted[triggered, 1:] = severe_prices[1:]
    return adjusted, triggered


def backtest(base_dir: Path, out_dir: Path, validation_start: str) -> None:
    loaders, scales = make_dataloaders(validation_start=validation_start)
    datasets = {name: loaders[name].dataset for name in ("train", "valid", "test")}
    train = datasets["train"]
    x = train.features.numpy()
    y = scales["inverse_prices"](train.targets.numpy())
    margin = read_margins()
    fit = train.indices
    model = Ridge(alpha=10.0).fit(x[fit], margin[fit])
    severe_prices = np.median(y[fit][margin[fit] < 0.0], axis=0)
    thresholds = np.percentile(y[fit], 99, axis=0)
    metrics = []

    for split in ("valid", "test"):
        dataset = datasets[split]
        idx = dataset.indices
        baseline = pd.read_csv(base_dir / f"{split}_predictions.csv")
        expected_time = pd.to_datetime(dataset.target_periods, utc=True)
        if not pd.to_datetime(baseline["period_sgt"], utc=True).eq(expected_time).all():
            raise ValueError(f"{split} baseline predictions are misaligned")
        actual = baseline[[f"actual_{name}" for name in PRICE_COLUMNS]].to_numpy()
        original = baseline[[f"predicted_{name}" for name in PRICE_COLUMNS]].to_numpy()
        predicted_margin = model.predict(x[idx])
        adjusted, triggered = adjust_prices(original, predicted_margin, severe_prices)

        result = pd.DataFrame({"period_sgt": baseline["period_sgt"],
                               "predicted_capacity_margin_mw": predicted_margin,
                               "margin_expert_activated": triggered})
        for k, name in enumerate(PRICE_COLUMNS):
            result[f"actual_{name}"] = actual[:, k]
            result[f"baseline_{name}"] = original[:, k]
            result[f"predicted_{name}"] = adjusted[:, k]
            spike = actual[:, k] >= thresholds[k]
            for method, estimate in (("TCN", original[:, k]), ("TCN_plus_margin", adjusted[:, k])):
                error = np.abs(estimate - actual[:, k])
                metrics.append({"split": split, "method": method, "market": name,
                                "n": len(idx), "mae_sgd_mwh": error.mean(),
                                "train_p99_threshold": thresholds[k], "spike_n": int(spike.sum()),
                                "spike_mae_sgd_mwh": error[spike].mean() if spike.any() else np.nan,
                                "margin_mae_mw": np.abs(predicted_margin - margin[idx]).mean(),
                                "activated_n": int(triggered.sum()),
                                "activated_true_negative_margin_n": int((triggered & (margin[idx] < 0)).sum()),
                                "activated_nonnegative_margin_n": int((triggered & (margin[idx] >= 0)).sum())})
        result.to_csv(out_dir / f"{split}_predictions.csv", index=False)

    pd.DataFrame(metrics).to_csv(out_dir / "metrics.csv", index=False)
    (out_dir / "backtest_settings.json").write_text(json.dumps({
        "base_run": str(base_dir), "validation_start": validation_start,
        "ridge_alpha": 10.0, "margin_trigger_mw": 0.0,
        "reserve_expert_training_medians_sgd_mwh": dict(zip(PRICE_COLUMNS, severe_prices.tolist())),
        "training_last_period": scales["training_last_period"],
        "training_samples": len(fit), "training_negative_margin_periods": int((margin[fit] < 0).sum()),
        "input_columns": scales["input_columns"],
    }, indent=2), encoding="utf-8")


def november(base_dir: Path, out_dir: Path) -> None:
    """Refit the margin expert using only labels available at November's first decision."""
    metadata = json.loads((base_dir / "november_model_metadata.json").read_text(encoding="utf-8"))
    original = pd.read_csv(base_dir / "november_predictions.csv")
    periods = pd.read_csv(WIDE_CSV)
    time = pd.to_datetime(periods["period_sgt"], utc=True)
    cutoff = pd.Timestamp(metadata["training_last_period"]).tz_convert("UTC")
    fit = np.flatnonzero(time <= cutoff)
    columns = metadata["input_columns"]
    tag = lead_tag(2.0)
    periods["forecast_net_demand_mw"] = periods[f"forecast_load_mw_{tag}"] - periods[f"forecast_solar_mw_{tag}"]
    center = np.asarray(metadata["x_median"])
    scale = np.asarray(metadata["x_scale"])
    x = (periods[columns].to_numpy(dtype=float) - center) / scale
    margin = read_margins()
    model = Ridge(alpha=10.0).fit(x[fit], margin[fit])
    prices = periods.loc[:, PRICE_COLUMNS].to_numpy(dtype=float)
    severe_prices = np.median(prices[fit][margin[fit] < 0.0], axis=0)

    future = make_november_inputs({"forecast_lead_hours": 2.0})
    if not pd.to_datetime(original["period_sgt"], utc=True).eq(pd.to_datetime(future["period_sgt"], utc=True)).all():
        raise ValueError("November baseline predictions are misaligned")
    future_x = (future[columns].to_numpy(dtype=float) - center) / scale
    predicted_margin = model.predict(future_x)
    adjusted, triggered = adjust_prices(original[list(PRICE_COLUMNS)].to_numpy(),
                                        predicted_margin, severe_prices)
    result = pd.DataFrame(adjusted, columns=PRICE_COLUMNS)
    result.insert(0, "period_sgt", original["period_sgt"])
    result["predicted_capacity_margin_mw"] = predicted_margin
    result["margin_expert_activated"] = triggered
    result.to_csv(out_dir / "november_predictions.csv", index=False)
    (out_dir / "november_settings.json").write_text(json.dumps({
        "training_last_period": str(cutoff), "training_samples": len(fit),
        "training_negative_margin_periods": int((margin[fit] < 0).sum()),
        "reserve_expert_training_medians_sgd_mwh": dict(zip(PRICE_COLUMNS, severe_prices.tolist())),
        "november_activations": int(triggered.sum()),
    }, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", default="split_2p5m_0p5m")
    parser.add_argument("--run-name", default="margin_expert_2p5m")
    parser.add_argument("--validation-start", default="2026-09-16")
    args = parser.parse_args()
    base_dir = HERE / "outputs" / args.base_run
    out_dir = HERE / "outputs" / args.run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    backtest(base_dir, out_dir, args.validation_start)
    november(base_dir, out_dir)
    subprocess.run([sys.executable, str(HERE / "plot_results.py"), str(out_dir),
                    "margin_expert"], check=True)
    print(f"Saved two-stage price predictions and metrics to {out_dir}")


if __name__ == "__main__":
    main()
