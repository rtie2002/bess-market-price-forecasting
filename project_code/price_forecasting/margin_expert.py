"""Two-stage four-price experiment using a predicted capacity margin.

Run this file directly. It trains the four-price TCN first if its saved
baseline is missing, then trains the margin TCN and combines their forecasts.
Actual capacity margin is used only as a training target and for retrospective
evaluation; every validation, October, and November decision uses a margin
predicted from X.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Match train.py when VS Code's Run button selects .venv but the terminal has
# an active Conda environment containing PyTorch.
conda_prefix = os.environ.get("CONDA_PREFIX")
if conda_prefix and ".venv" in Path(sys.executable).parts:
    conda_python = Path(conda_prefix) / "python.exe"
    if conda_python.is_file() and conda_python.resolve() != Path(sys.executable).resolve():
        print(f"Using active Conda interpreter: {conda_python}", flush=True)
        raise SystemExit(subprocess.call([str(conda_python), *sys.argv]))

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset

from dataset_preprocessing import PRICE_COLUMNS, lead_tag
from train import (HERE, WIDE_CSV, PriceWindows, TCNPriceForecaster,
                   make_dataloaders, make_november_inputs)


MARGIN_CSV = (HERE.parents[1] / "(Part 1) Phase_1_Competition_Training_Datasets"
              / "training_market_clearing_prices.csv")


class MarginWindows(Dataset):
    """Reuse the price model's causal X window with a margin target."""

    def __init__(self, price_windows: PriceWindows, margin_scaled: np.ndarray):
        self.price_windows = price_windows
        self.margin_scaled = margin_scaled

    def __len__(self) -> int:
        return len(self.price_windows)

    def __getitem__(self, item: int):
        history, current, _ = self.price_windows[item]
        index = self.price_windows.indices[item]
        return history, current, torch.tensor([self.margin_scaled[index]], dtype=torch.float32)


def fit_margin_tcn(train: PriceWindows, margin: np.ndarray,
                   valid: PriceWindows | None, out_dir: Path,
                   epochs: int | None = None):
    """Train one margin head; select an epoch using validation margin loss."""
    config = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    torch.manual_seed(config["training"]["seed"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    center = float(np.median(margin[train.indices]))
    width = float(np.percentile(margin[train.indices], 75) - np.percentile(margin[train.indices], 25))
    if width == 0:
        width = 1.0
    scaled = (margin - center) / width
    n_features = train.features.shape[1]
    model = TCNPriceForecaster(n_features, n_features, n_outputs=1, **{
        key: value for key, value in config["model"].items() if key != "name"
    }).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["training"]["learning_rate"],
                                  weight_decay=config["training"]["weight_decay"])
    max_epochs = epochs or config["training"]["max_epochs"]
    best_loss, best_epoch, patience = float("inf"), 0, 0
    records = []
    for epoch in range(1, max_epochs + 1):
        losses = {}
        for split, price_windows in (("train", train), ("valid", valid)):
            if price_windows is None:
                continue
            model.train(split == "train")
            dataset = MarginWindows(price_windows, scaled)
            loader = DataLoader(dataset, batch_size=config["training"]["batch_size"],
                                shuffle=split == "train")
            total = 0.0
            for history, current, target in loader:
                history, current, target = (value.to(device) for value in (history, current, target))
                with torch.set_grad_enabled(split == "train"):
                    loss = F.huber_loss(model(history, current), target,
                                        delta=config["training"]["huber_delta"])
                    if split == "train":
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                total += loss.item() * len(target)
            losses[split] = total / len(dataset)
        records.append({"epoch": epoch, **{f"{split}_huber": value for split, value in losses.items()}})
        if valid is None:
            if epoch % 10 == 0 or epoch == max_epochs:
                print(f"margin refit {epoch:03d}/{max_epochs} train {losses['train']:.4f}", flush=True)
        elif losses["valid"] < best_loss:
            best_loss, best_epoch, patience = losses["valid"], epoch, 0
            torch.save(model.state_dict(), out_dir / "margin_tcn_best.pt")
        else:
            patience += 1
            if patience >= config["training"]["early_stopping_patience"]:
                break
        if valid is not None and (epoch % 10 == 0 or patience == 0):
            print(f"margin epoch {epoch:03d} train {losses['train']:.4f} valid {losses['valid']:.4f}", flush=True)
    pd.DataFrame(records).to_csv(out_dir / ("margin_tcn_loss.csv" if valid else "margin_tcn_refit_loss.csv"), index=False)
    if valid is not None:
        model.load_state_dict(torch.load(out_dir / "margin_tcn_best.pt", map_location=device, weights_only=True))
    return model, center, width, best_epoch if valid is not None else max_epochs


def predict_margin_tcn(model, x: np.ndarray, indices: np.ndarray,
                       window: int, center: float, width: float) -> np.ndarray:
    model.eval()
    device = next(model.parameters()).device
    estimates = []
    with torch.no_grad():
        for start in range(0, len(indices), 128):
            batch = indices[start:start + 128]
            history = torch.tensor(np.stack([x[i-window:i] for i in batch]),
                                   dtype=torch.float32, device=device)
            current = torch.tensor(x[batch], dtype=torch.float32, device=device)
            estimates.append(model(history, current)[:, 0].cpu().numpy())
    return np.concatenate(estimates) * width + center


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
    """Use training-event price medians only where predicted margin is negative."""
    adjusted = base.copy()
    triggered = predicted_margin < 0.0
    adjusted[triggered] = severe_prices
    return adjusted, triggered


def backtest(base_dir: Path, out_dir: Path, validation_start: str,
             margin_model: str) -> int:
    loaders, scales = make_dataloaders(validation_start=validation_start)
    datasets = {name: loaders[name].dataset for name in ("train", "valid", "test")}
    train = datasets["train"]
    x = train.features.numpy()
    y = scales["inverse_prices"](train.targets.numpy())
    margin = read_margins()
    fit = train.indices
    if margin_model == "tcn":
        model, margin_center, margin_width, best_epoch = fit_margin_tcn(
            train, margin, datasets["valid"], out_dir)
    else:
        model = Ridge(alpha=10.0).fit(x[fit], margin[fit])
        best_epoch = 0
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
        predicted_margin = (predict_margin_tcn(model, x, idx, train.window,
                                                margin_center, margin_width)
                            if margin_model == "tcn" else model.predict(x[idx]))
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
                residual = estimate - actual[:, k]
                error = np.abs(residual)
                metrics.append({"split": split, "method": method, "market": name,
                                "n": len(idx), "mae_sgd_mwh": error.mean(),
                                "rmse_sgd_mwh": np.sqrt(np.mean(residual**2)),
                                "bias_sgd_mwh": residual.mean(),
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
        "test_start": scales["test_start"],
        "margin_model": margin_model, "margin_model_best_epoch": best_epoch,
        "margin_center": margin_center if margin_model == "tcn" else None,
        "margin_width": margin_width if margin_model == "tcn" else None,
        "ridge_alpha": 10.0 if margin_model == "ridge" else None,
        "margin_trigger_mw": 0.0,
        "scarcity_expert_training_medians_sgd_mwh": dict(zip(PRICE_COLUMNS, severe_prices.tolist())),
        "training_last_period": scales["training_last_period"],
        "training_samples": len(fit), "training_negative_margin_periods": int((margin[fit] < 0).sum()),
        "input_columns": scales["input_columns"],
    }, indent=2), encoding="utf-8")
    return best_epoch


def november(base_dir: Path, out_dir: Path, margin_model: str, best_epoch: int) -> None:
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
    if margin_model == "tcn":
        local_time = time.dt.tz_convert("Asia/Singapore")
        usable = fit[fit >= 48]
        dummy_prices = np.zeros((len(x), len(PRICE_COLUMNS)), dtype=float)
        windows = PriceWindows(x, dummy_prices, usable, 48, local_time)
        model, margin_center, margin_width, _ = fit_margin_tcn(
            windows, margin, None, out_dir, epochs=best_epoch)
        torch.save(model.state_dict(), out_dir / "margin_tcn_november.pt")
    else:
        model = Ridge(alpha=10.0).fit(x[fit], margin[fit])
    prices = periods.loc[:, PRICE_COLUMNS].to_numpy(dtype=float)
    severe_prices = np.median(prices[fit][margin[fit] < 0.0], axis=0)

    future = make_november_inputs({"forecast_lead_hours": 2.0})
    if not pd.to_datetime(original["period_sgt"], utc=True).eq(pd.to_datetime(future["period_sgt"], utc=True)).all():
        raise ValueError("November baseline predictions are misaligned")
    future_x = (future[columns].to_numpy(dtype=float) - center) / scale
    if margin_model == "tcn":
        joined_x = np.concatenate([x[-48:], future_x], axis=0)
        predicted_margin = predict_margin_tcn(model, joined_x,
                                               np.arange(48, len(joined_x)), 48,
                                               margin_center, margin_width)
    else:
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
        "margin_model": margin_model, "margin_model_epochs": best_epoch,
        "margin_center": margin_center if margin_model == "tcn" else None,
        "margin_width": margin_width if margin_model == "tcn" else None,
        "training_negative_margin_periods": int((margin[fit] < 0).sum()),
        "scarcity_expert_training_medians_sgd_mwh": dict(zip(PRICE_COLUMNS, severe_prices.tolist())),
        "november_activations": int(triggered.sum()),
    }, indent=2), encoding="utf-8")


def main() -> None:
    config = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", default=config["runs"]["price"])
    parser.add_argument("--run-name", default=config["runs"]["margin_expert"])
    parser.add_argument("--validation-start", default=config["split"]["validation_start"])
    parser.add_argument("--margin-model", choices=("ridge", "tcn"), default="tcn")
    args = parser.parse_args()
    base_dir = HERE / "outputs" / args.base_run
    out_dir = HERE / "outputs" / args.run_name
    print(f"Margin expert: baseline={base_dir.name}, output={out_dir.name}, "
          f"validation starts {args.validation_start}", flush=True)
    # One-click run: reuse a complete price run; otherwise build it before
    # fitting the separate margin model. Generated outputs are not in Git.
    baseline_files = ("best_model.pt", "model_metadata.json", "valid_predictions.csv",
                      "test_predictions.csv", "november_predictions.csv",
                      "november_model_metadata.json")
    baseline_ready = all((base_dir / name).is_file() for name in baseline_files)
    if baseline_ready:
        saved = json.loads((base_dir / "model_metadata.json").read_text(encoding="utf-8"))
        saved_test_start = saved.get("test_start") or pd.read_csv(
            base_dir / "test_predictions.csv", usecols=["period_sgt"], nrows=1
        )["period_sgt"].iloc[0]
        baseline_ready = (
            pd.Timestamp(saved["validation_start"]) == pd.Timestamp(args.validation_start, tz="Asia/Singapore")
            and pd.Timestamp(saved_test_start) == pd.Timestamp(config["split"]["test_start"], tz="Asia/Singapore")
        )
    if not baseline_ready:
        print("Four-price baseline is missing or uses another split; training it first.", flush=True)
        subprocess.run([sys.executable, str(HERE / "train.py"),
                        "--validation-start", args.validation_start,
                        "--run-name", args.base_run], check=True)
    else:
        print("Reusing the saved four-price baseline.", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_epoch = backtest(base_dir, out_dir, args.validation_start, args.margin_model)
    november(base_dir, out_dir, args.margin_model, best_epoch)
    subprocess.run([sys.executable, str(HERE / "plot_results.py"), str(out_dir),
                    "margin_expert"], check=True)
    print(f"Saved two-stage price predictions and metrics to {out_dir}")


if __name__ == "__main__":
    main()
