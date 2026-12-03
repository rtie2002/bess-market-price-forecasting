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

    def __init__(self, price_windows: PriceWindows, targets_scaled: np.ndarray):
        self.price_windows = price_windows
        self.targets_scaled = targets_scaled

    def __len__(self) -> int:
        return len(self.price_windows)

    def __getitem__(self, item: int):
        history, current, _ = self.price_windows[item]
        index = self.price_windows.indices[item]
        return history, current, torch.tensor(self.targets_scaled[index], dtype=torch.float32)


class ShiftedDemandWindows(Dataset):
    """Training-only load-shift counterfactuals near the scarcity boundary.

    A +delta MW change in target forecast load implies -delta MW in the
    target margin, holding supply and forecast error fixed. Historical X and
    validation data are never changed.
    """

    def __init__(self, base: MarginWindows, margin: np.ndarray,
                 margin_width: float, x_scale: np.ndarray,
                 input_columns: tuple[str, ...]):
        self.base = base
        self.eligible = np.flatnonzero(margin[base.price_windows.indices] < 300.0)
        self.shifts_mw = np.array([-120.0, -60.0, 60.0, 120.0])
        self.columns = [input_columns.index(name) for name in (
            "forecast_load_mw_3h", "forecast_load_mw_2h",
            "forecast_net_demand_mw")]
        self.x_scale = x_scale
        self.margin_width = margin_width

    def __len__(self):
        return len(self.base) + len(self.eligible) * len(self.shifts_mw)

    def __getitem__(self, item):
        if item < len(self.base):
            return self.base[item]
        synthetic = item - len(self.base)
        original = int(self.eligible[synthetic // len(self.shifts_mw)])
        shift = float(self.shifts_mw[synthetic % len(self.shifts_mw)])
        history, current, target = self.base[original]
        current = current.clone()
        target = target.clone()
        for j in self.columns:
            current[j] += shift / self.x_scale[j]
        target[0] -= shift / self.margin_width
        return history, current, target


def fit_margin_tcn(train: PriceWindows, margin: np.ndarray,
                   valid: PriceWindows | None, out_dir: Path,
                   epochs: int | None = None, scarcity_weight: float = 0.0,
                   scarcity_width_mw: float = 300.0,
                   aux_demand_weight: float = 0.0,
                   aux_event_weight: float = 0.0,
                   condition_current: bool = False,
                   augment_demand_shifts: bool = False,
                   x_scale: np.ndarray | None = None,
                   input_columns: tuple[str, ...] | None = None,
                   seed: int | None = None):
    """Train one margin head; select an epoch using validation margin loss."""
    config = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    torch.manual_seed(config["training"]["seed"] if seed is None else seed)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    center = float(np.median(margin[train.indices]))
    width = float(np.percentile(margin[train.indices], 75) - np.percentile(margin[train.indices], 25))
    if width == 0:
        width = 1.0
    scaled = ((margin - center) / width)[:, None]
    if aux_demand_weight:
        demand_error = read_net_demand_errors()
        error_center = float(np.median(demand_error[train.indices]))
        error_width = float(np.percentile(demand_error[train.indices], 75)
                            - np.percentile(demand_error[train.indices], 25)) or 1.0
        scaled = np.column_stack((scaled[:, 0], (demand_error - error_center) / error_width))
    if aux_event_weight:
        scaled = np.column_stack((scaled[:, 0], (margin < 0).astype(float)))
    n_features = train.features.shape[1]
    model = TCNPriceForecaster(n_features, n_features, n_outputs=scaled.shape[1],
                               condition_current=condition_current, **{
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
            if split == "train" and augment_demand_shifts:
                dataset = ShiftedDemandWindows(dataset, margin, width,
                                               x_scale, input_columns)
            loader = DataLoader(dataset, batch_size=config["training"]["batch_size"],
                                shuffle=split == "train")
            total = 0.0
            for history, current, target in loader:
                history, current, target = (value.to(device) for value in (history, current, target))
                with torch.set_grad_enabled(split == "train"):
                    model_output = model(history, current)
                    per_item = F.huber_loss(model_output, target,
                                            delta=config["training"]["huber_delta"],
                                            reduction="none")
                    if split == "train" and scarcity_weight:
                        # Upweight scarce or nearly scarce training examples.
                        # The weight uses the training label only, never a future input.
                        raw_margin = target[:, :1] * width + center
                        weights = 1.0 + scarcity_weight * torch.exp(
                            -torch.clamp(raw_margin, min=0.0) / scarcity_width_mw)
                        loss = (per_item[:, :1] * weights).mean()
                    else:
                        loss = per_item[:, 0].mean()
                    if split == "train" and aux_demand_weight:
                        loss = loss + aux_demand_weight * per_item[:, 1].mean()
                    if split == "train" and aux_event_weight:
                        event_loss = F.binary_cross_entropy_with_logits(
                            model_output[:, 1], target[:, 1],
                            pos_weight=torch.tensor(40.0, device=device))
                        loss = loss + aux_event_weight * event_loss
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
                       window: int, center: float, width: float,
                       return_events: bool = False):
    model.eval()
    device = next(model.parameters()).device
    estimates = []
    event_probabilities = []
    with torch.no_grad():
        for start in range(0, len(indices), 128):
            batch = indices[start:start + 128]
            history = torch.tensor(np.stack([x[i-window:i] for i in batch]),
                                   dtype=torch.float32, device=device)
            current = torch.tensor(x[batch], dtype=torch.float32, device=device)
            output = model(history, current)
            estimates.append(output[:, 0].cpu().numpy())
            if return_events:
                event_probabilities.append(torch.sigmoid(output[:, 1]).cpu().numpy())
    predicted_margin = np.concatenate(estimates) * width + center
    if return_events:
        return predicted_margin, np.concatenate(event_probabilities)
    return predicted_margin


def read_margins() -> np.ndarray:
    """Align the auxiliary training target to the saved wide CSV by period."""
    wide_time = pd.to_datetime(pd.read_csv(WIDE_CSV, usecols=["period_sgt"])["period_sgt"], utc=True)
    source = pd.read_csv(MARGIN_CSV, usecols=["period_sgt", "raw_capacity_margin_mw"])
    source["period_sgt"] = pd.to_datetime(source["period_sgt"], utc=True)
    source = source.sort_values("period_sgt").reset_index(drop=True)
    if not source["period_sgt"].eq(wide_time.reset_index(drop=True)).all():
        raise ValueError("Capacity margin and wide forecasts are not aligned")
    return source["raw_capacity_margin_mw"].to_numpy(dtype=float)


def read_net_demand_errors() -> np.ndarray:
    """Training-only auxiliary label: realized minus 2-hour forecast net demand."""
    observed = pd.read_csv(MARGIN_CSV, usecols=["period_sgt", "net_demand_mw"])
    forecast = pd.read_csv(WIDE_CSV, usecols=["period_sgt", "forecast_load_mw_2h",
                                            "forecast_solar_mw_2h"])
    for frame in (observed, forecast):
        frame["period_sgt"] = pd.to_datetime(frame["period_sgt"], utc=True)
    aligned = forecast.merge(observed, on="period_sgt", validate="one_to_one")
    return (aligned["net_demand_mw"] - aligned["forecast_load_mw_2h"]
            + aligned["forecast_solar_mw_2h"]).to_numpy(dtype=float)


def adjust_prices(base: np.ndarray, predicted_margin: np.ndarray,
                  severe_prices: np.ndarray,
                  event_probabilities: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Use training-event price medians only where predicted margin is negative."""
    adjusted = base.copy()
    triggered = (predicted_margin < 0.0 if event_probabilities is None
                 else event_probabilities >= 0.5)
    adjusted[triggered] = severe_prices
    return adjusted, triggered


def backtest(base_dir: Path, out_dir: Path, validation_start: str,
             margin_model: str, scarcity_weight: float,
             scarcity_width_mw: float, aux_demand_weight: float,
             aux_event_weight: float, forecast_lead_hours: float,
             condition_current: bool, augment_demand_shifts: bool,
             seed: int, forecast_revisions: bool = False,
             short_pressure: bool = False) -> int:
    loaders, scales = make_dataloaders(validation_start=validation_start,
                                       forecast_lead_hours=forecast_lead_hours,
                                       forecast_revisions=forecast_revisions,
                                       short_pressure=short_pressure)
    datasets = {name: loaders[name].dataset for name in ("train", "valid", "test")}
    train = datasets["train"]
    x = train.features.numpy()
    y = scales["inverse_prices"](train.targets.numpy())
    margin = read_margins()
    fit = train.indices
    if margin_model == "tcn":
        model, margin_center, margin_width, best_epoch = fit_margin_tcn(
            train, margin, datasets["valid"], out_dir,
            scarcity_weight=scarcity_weight,
            scarcity_width_mw=scarcity_width_mw,
            aux_demand_weight=aux_demand_weight,
            aux_event_weight=aux_event_weight,
            condition_current=condition_current,
            augment_demand_shifts=augment_demand_shifts,
            x_scale=scales["x_scale"],
            input_columns=scales["input_columns"], seed=seed)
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
        prediction = (predict_margin_tcn(model, x, idx, train.window,
                                          margin_center, margin_width,
                                          return_events=bool(aux_event_weight))
                      if margin_model == "tcn" else model.predict(x[idx]))
        predicted_margin, event_probabilities = (prediction if aux_event_weight
                                                   else (prediction, None))
        adjusted, triggered = adjust_prices(original, predicted_margin, severe_prices,
                                             event_probabilities)

        result = pd.DataFrame({"period_sgt": baseline["period_sgt"],
                               "predicted_capacity_margin_mw": predicted_margin,
                               "margin_expert_activated": triggered})
        if event_probabilities is not None:
            result["predicted_scarcity_probability"] = event_probabilities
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
        "scarcity_weight": scarcity_weight,
        "scarcity_width_mw": scarcity_width_mw,
        "aux_demand_weight": aux_demand_weight,
        "aux_event_weight": aux_event_weight,
        "condition_current": condition_current,
        "augment_demand_shifts": augment_demand_shifts,
        "seed": seed,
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


def november(base_dir: Path, out_dir: Path, margin_model: str, best_epoch: int,
             scarcity_weight: float, scarcity_width_mw: float,
             aux_demand_weight: float, aux_event_weight: float,
             condition_current: bool, augment_demand_shifts: bool,
             seed: int) -> None:
    """Refit the margin expert using only labels available at November's first decision."""
    metadata = json.loads((base_dir / "november_model_metadata.json").read_text(encoding="utf-8"))
    original = pd.read_csv(base_dir / "november_predictions.csv")
    periods = pd.read_csv(WIDE_CSV)
    time = pd.to_datetime(periods["period_sgt"], utc=True)
    cutoff = pd.Timestamp(metadata["training_last_period"]).tz_convert("UTC")
    fit = np.flatnonzero(time <= cutoff)
    columns = metadata["input_columns"]
    lead = float(metadata.get("forecast_lead_hours", 2.0))
    window = int(metadata.get("history_window_steps", 48))
    tag = lead_tag(lead)
    periods["forecast_net_demand_mw"] = periods[f"forecast_load_mw_{tag}"] - periods[f"forecast_solar_mw_{tag}"]
    center = np.asarray(metadata["x_median"])
    scale = np.asarray(metadata["x_scale"])
    x = (periods[columns].to_numpy(dtype=float) - center) / scale
    margin = read_margins()
    if margin_model == "tcn":
        local_time = time.dt.tz_convert("Asia/Singapore")
        usable = fit[fit >= window]
        dummy_prices = np.zeros((len(x), len(PRICE_COLUMNS)), dtype=float)
        windows = PriceWindows(x, dummy_prices, usable, window, local_time)
        model, margin_center, margin_width, _ = fit_margin_tcn(
            windows, margin, None, out_dir, epochs=best_epoch,
            scarcity_weight=scarcity_weight,
            scarcity_width_mw=scarcity_width_mw,
            aux_demand_weight=aux_demand_weight,
            aux_event_weight=aux_event_weight,
            condition_current=condition_current,
            augment_demand_shifts=augment_demand_shifts,
            x_scale=scale,
            input_columns=tuple(columns), seed=seed)
        torch.save(model.state_dict(), out_dir / "margin_tcn_november.pt")
    else:
        model = Ridge(alpha=10.0).fit(x[fit], margin[fit])
    prices = periods.loc[:, PRICE_COLUMNS].to_numpy(dtype=float)
    severe_prices = np.median(prices[fit][margin[fit] < 0.0], axis=0)

    future = make_november_inputs({"forecast_lead_hours": lead})
    if not pd.to_datetime(original["period_sgt"], utc=True).eq(pd.to_datetime(future["period_sgt"], utc=True)).all():
        raise ValueError("November baseline predictions are misaligned")
    future_x = (future[columns].to_numpy(dtype=float) - center) / scale
    if margin_model == "tcn":
        joined_x = np.concatenate([x[-window:], future_x], axis=0)
        prediction = predict_margin_tcn(model, joined_x,
                                               np.arange(window, len(joined_x)), window,
                                               margin_center, margin_width,
                                               return_events=bool(aux_event_weight))
    else:
        prediction = model.predict(future_x)
    predicted_margin, event_probabilities = (prediction if aux_event_weight
                                               else (prediction, None))
    adjusted, triggered = adjust_prices(original[list(PRICE_COLUMNS)].to_numpy(),
                                        predicted_margin, severe_prices,
                                        event_probabilities)
    result = pd.DataFrame(adjusted, columns=PRICE_COLUMNS)
    result.insert(0, "period_sgt", original["period_sgt"])
    result["predicted_capacity_margin_mw"] = predicted_margin
    result["margin_expert_activated"] = triggered
    if event_probabilities is not None:
        result["predicted_scarcity_probability"] = event_probabilities
    result.to_csv(out_dir / "november_predictions.csv", index=False)
    (out_dir / "november_settings.json").write_text(json.dumps({
        "training_last_period": str(cutoff), "training_samples": len(fit),
        "forecast_lead_hours": lead,
        "margin_model": margin_model, "margin_model_epochs": best_epoch,
        "scarcity_weight": scarcity_weight,
        "scarcity_width_mw": scarcity_width_mw,
        "aux_demand_weight": aux_demand_weight,
        "aux_event_weight": aux_event_weight,
        "condition_current": condition_current,
        "augment_demand_shifts": augment_demand_shifts,
        "seed": seed,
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
    parser.add_argument("--scarcity-weight", type=float, default=0.0)
    parser.add_argument("--scarcity-width-mw", type=float, default=300.0)
    parser.add_argument("--aux-demand-weight", type=float, default=0.0)
    parser.add_argument("--aux-event-weight", type=float, default=0.0)
    parser.add_argument("--forecast-lead-hours", type=float,
                        default=config["data"]["forecast_lead_hours"])
    parser.add_argument("--backtest-only", action="store_true")
    parser.add_argument("--refit-only", action="store_true",
                        help="Refit November from the saved margin backtest epoch and settings")
    parser.add_argument("--skip-plots", action="store_true")
    parser.add_argument("--condition-current", action="store_true",
                        help="Modulate the margin TCN history using current forecasts")
    parser.add_argument("--augment-demand-shifts", action="store_true",
                        help="Add training-only, physically consistent near-scarcity load shifts")
    parser.add_argument("--seed", type=int, default=config["training"]["seed"])
    parser.add_argument("--forecast-revisions", action="store_true",
                        help="Add 3h-to-2h load and solar revisions to the margin backtest")
    parser.add_argument("--short-pressure", action="store_true",
                        help="Add 30/60 minute net-demand and known-outage changes")
    args = parser.parse_args()
    if args.forecast_revisions and not args.backtest_only:
        parser.error("--forecast-revisions requires --backtest-only")
    if args.short_pressure and not args.backtest_only:
        parser.error("--short-pressure requires --backtest-only")
    if args.aux_event_weight and (args.margin_model != "tcn" or args.aux_demand_weight):
        parser.error("The event head requires the TCN and cannot share the second head with demand error")
    if args.backtest_only and args.refit_only:
        parser.error("Choose --backtest-only or --refit-only")
    base_dir = HERE / "outputs" / args.base_run
    out_dir = HERE / "outputs" / args.run_name
    if args.refit_only:
        saved = json.loads((out_dir / "backtest_settings.json").read_text(encoding="utf-8"))
        metadata = json.loads((base_dir / "november_model_metadata.json").read_text(encoding="utf-8"))
        if (float(metadata.get("forecast_lead_hours", 2.0)) != args.forecast_lead_hours
                or metadata["input_columns"] != saved["input_columns"]
                or Path(saved["base_run"]).name != base_dir.name):
            parser.error("Saved margin backtest and November price model do not match")
        november(base_dir, out_dir, saved["margin_model"], saved["margin_model_best_epoch"],
                 saved["scarcity_weight"], saved["scarcity_width_mw"],
                 saved["aux_demand_weight"], saved["aux_event_weight"],
                 saved.get("condition_current", False), saved.get("augment_demand_shifts", False),
                 saved.get("seed") or config["training"]["seed"])
        return
    print(f"Margin expert: baseline={base_dir.name}, output={out_dir.name}, "
          f"validation starts {args.validation_start}", flush=True)
    # One-click run: reuse a complete price run; otherwise build it before
    # fitting the separate margin model. Generated outputs are not in Git.
    baseline_files = ["best_model.pt", "model_metadata.json", "valid_predictions.csv",
                      "test_predictions.csv"]
    if not args.backtest_only:
        baseline_files += ["november_predictions.csv", "november_model_metadata.json"]
    baseline_ready = all((base_dir / name).is_file() for name in baseline_files)
    if baseline_ready:
        saved = json.loads((base_dir / "model_metadata.json").read_text(encoding="utf-8"))
        saved_test_start = saved.get("test_start") or pd.read_csv(
            base_dir / "test_predictions.csv", usecols=["period_sgt"], nrows=1
        )["period_sgt"].iloc[0]
        baseline_ready = (
            pd.Timestamp(saved["validation_start"]) == pd.Timestamp(args.validation_start, tz="Asia/Singapore")
            and pd.Timestamp(saved_test_start) == pd.Timestamp(config["split"]["test_start"], tz="Asia/Singapore")
            and float(saved["forecast_lead_hours"]) == args.forecast_lead_hours
        )
    if not baseline_ready:
        print("Four-price baseline is missing or uses another split; training it first.", flush=True)
        command = [sys.executable, str(HERE / "train.py"),
                   "--validation-start", args.validation_start,
                   "--run-name", args.base_run,
                   "--seed", str(args.seed),
                   "--forecast-lead-hours", str(args.forecast_lead_hours)]
        if args.backtest_only:
            command.append("--backtest-only")
        if args.skip_plots:
            command.append("--skip-plots")
        subprocess.run(command, check=True)
    else:
        print("Reusing the saved four-price baseline.", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_epoch = backtest(base_dir, out_dir, args.validation_start, args.margin_model,
                          args.scarcity_weight, args.scarcity_width_mw,
                          args.aux_demand_weight, args.aux_event_weight,
                          args.forecast_lead_hours, args.condition_current,
                          args.augment_demand_shifts, args.seed, args.forecast_revisions,
                          args.short_pressure)
    if not args.backtest_only:
        november(base_dir, out_dir, args.margin_model, best_epoch,
                 args.scarcity_weight, args.scarcity_width_mw,
                 args.aux_demand_weight, args.aux_event_weight,
                 args.condition_current, args.augment_demand_shifts,
                 args.seed)
    if not args.skip_plots:
        subprocess.run([sys.executable, str(HERE / "plot_results.py"), str(out_dir),
                        "margin_expert"], check=True)
    print(f"Saved two-stage price predictions and metrics to {out_dir}")


if __name__ == "__main__":
    main()
