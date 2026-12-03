"""Train a four-price TCN and export October and November forecasts."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

# VS Code can run this file with .venv even while its terminal says (nilm).
# In that case, restart in the Python from the active Conda environment before
# importing PyTorch. The restarted process does not enter this branch again.
conda_prefix = os.environ.get("CONDA_PREFIX")
if conda_prefix and ".venv" in Path(sys.executable).parts:
    conda_python = Path(conda_prefix) / "python.exe"
    if conda_python.is_file() and conda_python.resolve() != Path(sys.executable).resolve():
        print(f"Using active Conda interpreter: {conda_python}", flush=True)
        raise SystemExit(subprocess.call([str(conda_python), *sys.argv]))

import numpy as np
import pandas as pd
import torch
import yaml
from models.tcn import TCNPriceForecaster
from torch.utils.data import DataLoader, Dataset

from dataset_preprocessing import (CALENDAR_COLUMNS, DATASET_DIR, LEADS,
                                   PRICE_COLUMNS, build_wide_training_dataset, lead_tag)


HERE = Path(__file__).resolve().parent
WIDE_CSV = HERE / "dataset" / "training_forecasts_wide_with_prices.csv"
NOVEMBER_CSV = HERE.parents[1] / "Phase_1_Competition_Test_Dataset" / "november_pre_dispatch_forecasts.csv"
OUTPUT_DIR = HERE / "outputs" / "tcn_first_run"

class PriceWindows(Dataset):
    """Return historical X, target-period X, and four price labels per sample."""

    def __init__(self, features: np.ndarray, targets: np.ndarray,
                 indices: np.ndarray, window: int, periods: pd.Series) -> None:
        self.features = torch.from_numpy(features.astype(np.float32))
        self.targets = torch.from_numpy(targets.astype(np.float32))
        self.indices = indices
        self.window = window
        self.target_periods = periods.iloc[indices].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        i = int(self.indices[item])
        return self.features[i - self.window:i], self.features[i], self.targets[i]


def make_dataloaders(config_path: Path = HERE / "config.yaml",
                     validation_start: str | None = None,
                     forecast_lead_hours: float | None = None,
                     forecast_revisions: bool = False,
                     short_pressure: bool = False) -> tuple[dict, dict]:
    """Read the saved dataset and build chronological train/valid/test loaders.

    The wide CSV has all four forecast vintages. Only vintages issued by the
    configured decision time are selected as model inputs.
    """
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    window = int(config["data"]["history_window_steps"])
    lead_hours = float(forecast_lead_hours if forecast_lead_hours is not None
                       else config["data"]["forecast_lead_hours"])
    if lead_hours not in LEADS:
        raise ValueError(f"Choose a forecast lead from {LEADS}")

    if not WIDE_CSV.is_file():
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        build_wide_training_dataset().to_csv(WIDE_CSV, index=False)
        print(f"Created {WIDE_CSV}", flush=True)
    periods = pd.read_csv(WIDE_CSV)
    if tuple(periods.columns[-4:]) != PRICE_COLUMNS:
        raise ValueError("The saved CSV must end with the four price labels")
    periods["period_sgt"] = pd.to_datetime(
        periods["period_sgt"], utc=True
    ).dt.tz_convert("Asia/Singapore")
    periods = periods.sort_values("period_sgt").reset_index(drop=True)
    time = periods["period_sgt"]
    if time.duplicated().any() or not time.diff().iloc[1:].eq(pd.Timedelta(minutes=30)).all():
        raise ValueError("Expected unique, continuous half-hour target periods")

    # For a 2-hour decision, 3h and 2h vintages are available; 1h and 0.5h
    # are still in the CSV but must not enter X. Source issue times were
    # checked when dataset_preprocessing.py generated the CSV.
    available = [lead for lead in LEADS if lead >= lead_hours]
    current_tag = lead_tag(lead_hours)
    periods["forecast_net_demand_mw"] = (
        periods[f"forecast_load_mw_{current_tag}"]
        - periods[f"forecast_solar_mw_{current_tag}"]
    )
    input_columns = (
        *(f"forecast_load_mw_{lead_tag(lead)}" for lead in available),
        *(f"forecast_solar_mw_{lead_tag(lead)}" for lead in available),
        *(f"known_outage_mw_at_issue_{lead_tag(lead)}" for lead in available),
        "forecast_net_demand_mw",
        *CALENDAR_COLUMNS,
    )

    if forecast_revisions:
        if lead_hours != 2.0:
            raise ValueError("The 3h-to-2h revision experiment requires a 2h decision")
        for column in ("forecast_load_mw", "forecast_solar_mw"):
            revision = f"{column}_revision_3h_to_2h"
            periods[revision] = periods[f"{column}_2h"] - periods[f"{column}_3h"]
            input_columns += (revision,)

    if short_pressure:
        sources = ("forecast_net_demand_mw", f"known_outage_mw_at_issue_{current_tag}")
        for source in sources:
            for lag in (1, 2):
                change = f"{source}_change_{lag * 30}min"
                # Past target rows use the same lead, so were issued earlier.
                periods[change] = periods[source].diff(lag)
                periods.loc[:lag - 1, change] = 0.0
                input_columns += (change,)

    # The first validation forecast is made before its target period, so
    # exclude training labels whose delivery ends after that decision.
    valid_start = pd.Timestamp(validation_start or config["split"]["validation_start"],
                               tz="Asia/Singapore")
    test_start = pd.Timestamp(config["split"]["test_start"], tz="Asia/Singapore")
    if valid_start >= test_start:
        raise ValueError("Validation must start before the test period")
    indices = np.arange(window, len(periods))
    first_valid_asof = valid_start - pd.Timedelta(hours=lead_hours)
    first_test_asof = test_start - pd.Timedelta(hours=lead_hours)
    train_idx = indices[(time.iloc[indices] + pd.Timedelta(minutes=30)) <= first_valid_asof]
    # The checkpoint used for the first test decision cannot be selected with
    # validation prices whose delivery period ends after that decision.
    valid_idx = indices[(time.iloc[indices] >= valid_start)
                        & ((time.iloc[indices] + pd.Timedelta(minutes=30)) <= first_test_asof)]
    test_idx = indices[time.iloc[indices] >= test_start]

    x = periods.loc[:, input_columns].to_numpy(dtype=np.float64)
    y = periods.loc[:, PRICE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Missing or non-finite input/price in saved CSV")

    # Normalize each X column and each of the four price columns separately.
    # Fit the constants on training dates only; validation/test dates must not
    # influence them. fit_x also includes the first `window` rows: those rows
    # are input history for training samples, but are never training labels.
    fit_x = x[:train_idx[-1] + 1]
    # For input column j: median_j = median(fit_x[:, j]);
    # IQR_j = Q75(fit_x[:, j]) - Q25(fit_x[:, j]). IQR measures the width
    # of the middle 50% of values and is less affected by rare extremes
    # than the standard deviation used in z-score normalization.
    x_median = np.median(fit_x, axis=0)
    x_scale = np.subtract(*np.percentile(fit_x, [75, 25], axis=0))
    # Sparse outage MW has IQR=0. Use its training standard deviation instead,
    # so 1000 MW does not enter the network as 1000 while load is near 1.
    # Keep binary calendar flags in their original 0/1 range.
    for j, column in enumerate(input_columns):
        if x_scale[j] == 0:
            x_scale[j] = (np.std(fit_x[:, j]) if column != "is_weekend" else 1.0)
    x_scale[x_scale == 0] = 1.0
    # Use only price labels selected for training, and fit a different median
    # and IQR for Energy, Primary, Contingency, and Regulation (axis=0).
    y_median = np.median(y[train_idx], axis=0)
    y_scale = np.subtract(*np.percentile(y[train_idx], [75, 25], axis=0))
    y_scale[y_scale == 0] = 1.0
    # X_scaled_j = (X_j - median_j) / IQR_j. This applies to every row after
    # the constants have been fit; X itself is not passed through asinh.
    x = (x - x_median) / x_scale
    # y_scaled_k = asinh((price_k - median_k) / IQR_k). asinh compresses large
    # positive AND negative deviations while remaining defined at zero.
    # A model predicts y_scaled; recover S$/MWh with the inverse below:
    # price_k = median_k + IQR_k * sinh(predicted_y_scaled_k).
    y = np.arcsinh((y - y_median) / y_scale)

    batch_size = int(config["training"]["batch_size"])
    loaders = {
        "train": DataLoader(PriceWindows(x, y, train_idx, window, time),
                            batch_size=batch_size, shuffle=True),
        "valid": DataLoader(PriceWindows(x, y, valid_idx, window, time),
                            batch_size=batch_size, shuffle=False),
        "test": DataLoader(PriceWindows(x, y, test_idx, window, time),
                           batch_size=batch_size, shuffle=False),
    }
    scales = {
        "input_columns": input_columns,
        "price_columns": PRICE_COLUMNS,
        "forecast_lead_hours": lead_hours,
        "history_window_steps": window,
        "training_last_period": str(time.iloc[train_idx[-1]]),
        "validation_start": str(valid_start),
        "test_start": str(test_start),
        "october_history": periods.loc[time >= pd.Timestamp("2026-10-31", tz="Asia/Singapore"), ["period_sgt", *input_columns]].tail(window).copy(),
        "x_median": x_median,
        "x_scale": x_scale,
        "y_median": y_median,
        "y_scale": y_scale,
        "inverse_prices": lambda z: y_median + y_scale * np.sinh(z),
    }
    return loaders, scales


def predict_loader(model, loader, device, scales):
    """Return real and predicted prices in S$/MWh, in time order."""
    model.eval()
    actual, predicted = [], []
    with torch.no_grad():
        for history, current, target in loader:
            estimate = model(history.to(device), current.to(device)).cpu().numpy()
            predicted.append(estimate)
            actual.append(target.numpy())
    inverse = scales["inverse_prices"]
    return inverse(np.concatenate(actual)), inverse(np.concatenate(predicted))


def make_november_inputs(scales):
    """Use only forecast vintages issued by each November decision time."""
    f = pd.read_csv(NOVEMBER_CSV, usecols=[
        "period_sgt", "issue_time_sgt", "lead_hours", "forecast_load_mw",
        "forecast_solar_mw", "known_outage_mw_at_issue",
    ])
    f["period_sgt"] = pd.to_datetime(f["period_sgt"], utc=True).dt.tz_convert("Asia/Singapore")
    f["issue_time_sgt"] = pd.to_datetime(f["issue_time_sgt"], utc=True).dt.tz_convert("Asia/Singapore")
    if f.duplicated(["period_sgt", "lead_hours"]).any():
        raise ValueError("Duplicate November target/lead pairs")
    if not f["issue_time_sgt"].eq(f["period_sgt"] - pd.to_timedelta(f["lead_hours"], unit="h")).all():
        raise ValueError("A November forecast was issued at the wrong time")
    out = pd.DataFrame({"period_sgt": sorted(f["period_sgt"].unique())})
    for lead in LEADS:
        tag = lead_tag(lead)
        v = f.loc[np.isclose(f["lead_hours"], lead), [
            "period_sgt", "forecast_load_mw", "forecast_solar_mw",
            "known_outage_mw_at_issue",
        ]].copy()
        v = v.rename(columns={name: f"{name}_{tag}" for name in v.columns if name != "period_sgt"})
        out = out.merge(v, on="period_sgt", how="left", validate="one_to_one")
    if out.isna().any().any() or not out["period_sgt"].diff().iloc[1:].eq(pd.Timedelta(minutes=30)).all():
        raise ValueError("Missing or discontinuous November forecasts")
    time = out["period_sgt"]
    hour = time.dt.hour + time.dt.minute / 60
    day = time.dt.dayofweek
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * day / 7)
    out["dow_cos"] = np.cos(2 * np.pi * day / 7)
    out["is_weekend"] = (day >= 5).astype(float)
    tag = lead_tag(scales["forecast_lead_hours"])
    out["forecast_net_demand_mw"] = out[f"forecast_load_mw_{tag}"] - out[f"forecast_solar_mw_{tag}"]
    return out


def predict_november(model, scales, device):
    future = make_november_inputs(scales)
    past = scales["october_history"]
    data = pd.concat([past, future], ignore_index=True)
    x = data.loc[:, scales["input_columns"]].to_numpy(dtype=np.float64)
    x = (x - scales["x_median"]) / scales["x_scale"]
    window = scales["history_window_steps"]
    model.eval()
    predictions = []
    with torch.no_grad():
        for start in range(0, len(future), 128):
            ids = range(window + start, min(window + start + 128, len(x)))
            history = torch.tensor(np.stack([x[i-window:i] for i in ids]), dtype=torch.float32, device=device)
            current = torch.tensor(x[list(ids)], dtype=torch.float32, device=device)
            predictions.append(model(history, current).cpu().numpy())
    prices = scales["inverse_prices"](np.concatenate(predictions))
    result = pd.DataFrame(prices, columns=PRICE_COLUMNS)
    result.insert(0, "period_sgt", future["period_sgt"].astype(str))
    return result


def refit_for_november(config, backtest_scales, epochs, device):
    """Refit using labels available before the first November decision.

    October remains untouched for the reported backtest. Its labels can enter
    this separate final model only after that backtest has been recorded.
    """
    periods = pd.read_csv(WIDE_CSV)
    time = pd.to_datetime(periods["period_sgt"], utc=True).dt.tz_convert("Asia/Singapore")
    tag = lead_tag(backtest_scales["forecast_lead_hours"])
    periods["forecast_net_demand_mw"] = periods[f"forecast_load_mw_{tag}"] - periods[f"forecast_solar_mw_{tag}"]
    first_asof = pd.Timestamp("2026-11-01", tz="Asia/Singapore") - pd.Timedelta(hours=backtest_scales["forecast_lead_hours"])
    indices = np.arange(backtest_scales["history_window_steps"], len(periods))
    usable = indices[(time.iloc[indices] + pd.Timedelta(minutes=30)) <= first_asof]
    last = int(usable[-1])
    x = periods.loc[:, backtest_scales["input_columns"]].to_numpy(dtype=np.float64)
    y = periods.loc[:, PRICE_COLUMNS].to_numpy(dtype=np.float64)
    fit_x = x[:last + 1]
    x_median = np.median(fit_x, axis=0)
    x_scale = np.subtract(*np.percentile(fit_x, [75, 25], axis=0))
    for j, column in enumerate(backtest_scales["input_columns"]):
        if x_scale[j] == 0:
            x_scale[j] = np.std(fit_x[:, j]) if column != "is_weekend" else 1.0
    x_scale[x_scale == 0] = 1.0
    y_median = np.median(y[usable], axis=0)
    y_scale = np.subtract(*np.percentile(y[usable], [75, 25], axis=0))
    y_scale[y_scale == 0] = 1.0
    scaled_x = (x - x_median) / x_scale
    scaled_y = np.arcsinh((y - y_median) / y_scale)
    dataset = PriceWindows(scaled_x, scaled_y, usable, backtest_scales["history_window_steps"], time)
    loader = DataLoader(dataset, batch_size=config["training"]["batch_size"], shuffle=True)
    torch.manual_seed(config["training"]["seed"])
    n_features = len(backtest_scales["input_columns"])
    model = TCNPriceForecaster(n_features, n_features, **{
        key: value for key, value in config["model"].items() if key != "name"
    }).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["training"]["learning_rate"],
                                  weight_decay=config["training"]["weight_decay"])
    loss_fn = torch.nn.HuberLoss(delta=config["training"]["huber_delta"])
    records = []
    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for history, current, target in loader:
            history, current, target = (v.to(device) for v in (history, current, target))
            loss = loss_fn(model(history, current), target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(target)
        records.append({"epoch": epoch, "train_huber": total / len(dataset)})
        if epoch % 10 == 0 or epoch == epochs:
            print(f"final refit {epoch:03d}/{epochs} train {records[-1]['train_huber']:.4f}", flush=True)
    torch.save(model.state_dict(), OUTPUT_DIR / "november_model.pt")
    pd.DataFrame(records).to_csv(OUTPUT_DIR / "november_refit_loss.csv", index=False)
    scales = dict(backtest_scales, x_median=x_median, x_scale=x_scale,
                  y_median=y_median, y_scale=y_scale,
                  inverse_prices=lambda z: y_median + y_scale * np.sinh(z),
                  training_last_period=str(time.iloc[last]))
    metadata = {"fit_samples": len(dataset), "epochs": epochs,
                "condition_current": bool(config["model"].get("condition_current", False)),
                "training_last_period": str(time.iloc[last]),
                "forecast_lead_hours": scales["forecast_lead_hours"],
                "history_window_steps": scales["history_window_steps"],
                "first_november_decision": str(first_asof),
                "input_columns": scales["input_columns"], "price_columns": PRICE_COLUMNS,
                "x_median": x_median.tolist(), "x_scale": x_scale.tolist(),
                "y_median": y_median.tolist(), "y_scale": y_scale.tolist()}
    (OUTPUT_DIR / "november_model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return model, scales


def main():
    config = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validation-start", default=config["split"]["validation_start"],
                        help="First validation target date in Singapore time")
    parser.add_argument("--run-name", default=config["runs"]["price"],
                        help="Results subfolder under outputs/")
    parser.add_argument("--backtest-only", action="store_true",
                        help="Skip the separate November refit")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--refit-only", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--seed", type=int, help="Override the training seed for a controlled comparison")
    parser.add_argument("--condition-current", action="store_true",
                        help="Modulate TCN history with current-period forecast features")
    parser.add_argument("--forecast-lead-hours", type=float,
                        default=config["data"]["forecast_lead_hours"],
                        help="Counterfactual decision lead; must match forecast issue time")
    args = parser.parse_args()
    if args.seed is not None:
        config["training"]["seed"] = args.seed
    config["data"]["forecast_lead_hours"] = args.forecast_lead_hours
    if args.condition_current:
        config["model"]["condition_current"] = True
    global OUTPUT_DIR
    OUTPUT_DIR = HERE / "outputs" / args.run_name
    torch.manual_seed(config["training"]["seed"])
    np.random.seed(config["training"]["seed"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    loaders, scales = make_dataloaders(validation_start=args.validation_start,
                                       forecast_lead_hours=args.forecast_lead_hours)
    for split in ("train", "valid", "test"):
        periods = loaders[split].dataset.target_periods
        print(f"{split}: {len(periods)} targets, {periods.iloc[0]} to {periods.iloc[-1]}", flush=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE / "config.yaml", OUTPUT_DIR / "config.yaml")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_features = len(scales["input_columns"])
    model = TCNPriceForecaster(n_features, n_features, **{
        key: value for key, value in config["model"].items() if key != "name"
    }).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["training"]["learning_rate"],
                                  weight_decay=config["training"]["weight_decay"])
    loss_fn = torch.nn.HuberLoss(delta=config["training"]["huber_delta"])
    best_loss, best_epoch, patience = float("inf"), 0, 0
    records = []
    if not (args.export_only or args.refit_only):
        for epoch in range(1, config["training"]["max_epochs"] + 1):
            losses = {}
            for split in ("train", "valid"):
                model.train(split == "train")
                total = 0.0
                for history, current, target in loaders[split]:
                    history, current, target = (v.to(device) for v in (history, current, target))
                    with torch.set_grad_enabled(split == "train"):
                        loss = loss_fn(model(history, current), target)
                        if split == "train":
                            optimizer.zero_grad()
                            loss.backward()
                            optimizer.step()
                    total += loss.item() * len(target)
                losses[split] = total / len(loaders[split].dataset)
            records.append({"epoch": epoch, "train_huber": losses["train"], "valid_huber": losses["valid"]})
            print(f"epoch {epoch:03d} train {losses['train']:.4f} valid {losses['valid']:.4f}", flush=True)
            if losses["valid"] < best_loss:
                best_loss, best_epoch, patience = losses["valid"], epoch, 0
                torch.save(model.state_dict(), OUTPUT_DIR / "best_model.pt")
            else:
                patience += 1
                if patience >= config["training"]["early_stopping_patience"]:
                    break
        pd.DataFrame(records).to_csv(OUTPUT_DIR / "loss_history.csv", index=False)
    else:
        history = pd.read_csv(OUTPUT_DIR / "loss_history.csv")
        best = history.loc[history["valid_huber"].idxmin()]
        best_epoch, best_loss = int(best["epoch"]), float(best["valid_huber"])
    model.load_state_dict(torch.load(OUTPUT_DIR / "best_model.pt", map_location=device, weights_only=True))

    train_dataset = loaders["train"].dataset
    # Dataset storage contains all dates; select only training indices here.
    train_prices = scales["inverse_prices"](
        train_dataset.targets[train_dataset.indices].numpy()
    )
    spike_thresholds = np.percentile(train_prices, 99, axis=0)
    metrics = []
    for split in ("valid", "test"):
        actual, predicted = predict_loader(model, loaders[split], device, scales)
        result = pd.DataFrame({"period_sgt": loaders[split].dataset.target_periods.astype(str)})
        for k, name in enumerate(PRICE_COLUMNS):
            result[f"actual_{name}"] = actual[:, k]
            result[f"predicted_{name}"] = predicted[:, k]
            error = predicted[:, k] - actual[:, k]
            threshold = spike_thresholds[k]
            peak = actual[:, k] >= threshold
            metrics.append({"split": split, "market": name, "n": len(error),
                            "mae_sgd_mwh": np.mean(np.abs(error)),
                            "rmse_sgd_mwh": np.sqrt(np.mean(error**2)),
                            "bias_sgd_mwh": np.mean(error),
                            "train_p99_threshold": threshold, "spike_n": int(peak.sum()),
                            "spike_mae_sgd_mwh": np.mean(np.abs(error[peak])) if peak.any() else np.nan})
        result.to_csv(OUTPUT_DIR / f"{split}_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(OUTPUT_DIR / "metrics.csv", index=False)
    if not args.backtest_only:
        predict_november(model, scales, device).to_csv(OUTPUT_DIR / "november_predictions_pre_refit.csv", index=False)
    meta = {"best_epoch": best_epoch, "best_valid_huber": best_loss, "seed": config["training"]["seed"],
            "condition_current": bool(config["model"].get("condition_current", False)),
            "device": str(device), "input_columns": scales["input_columns"],
            "price_columns": PRICE_COLUMNS, "forecast_lead_hours": scales["forecast_lead_hours"],
            "training_last_period": scales["training_last_period"],
            "validation_start": scales["validation_start"],
            "test_start": scales["test_start"],
            "x_median": scales["x_median"].tolist(), "x_scale": scales["x_scale"].tolist(),
            "y_median": scales["y_median"].tolist(), "y_scale": scales["y_scale"].tolist()}
    (OUTPUT_DIR / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if not (args.export_only or args.backtest_only):
        final_model, final_scales = refit_for_november(config, scales, best_epoch, device)
        predict_november(final_model, final_scales, device).to_csv(
            OUTPUT_DIR / "november_predictions.csv", index=False)
    # Plot in a separate Python process to avoid the local Torch/Matplotlib
    # OpenMP conflict, while keeping the Run button as a one-step workflow.
    if not args.skip_plots:
        subprocess.run([sys.executable, str(HERE / "plot_results.py"), str(OUTPUT_DIR)], check=True)
    print(f"Saved results to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
