"""Train one shared TCN for four prices and capacity margin."""

import argparse
import json
import os
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, Dataset
import yaml

from dataset_preprocessing import CALENDAR_COLUMNS, PRICE_COLUMNS
from forecast_data import (HERE, WIDE_CSV, PriceWindows, make_dataloaders,
                           make_november_inputs, target_calendar_ids)
from models.tcn import CALENDAR_FUSIONS, MARKET_ONLY_MODES, SharedForecaster
from scarcity import adjust_prices, read_margins


SIGNALS = ("forecast_load_mw", "forecast_solar_mw", "known_outage_mw_at_issue")


class JointWindows(Dataset):
    def __init__(self, windows, latest, margin):
        self.windows = windows
        self.latest = latest
        self.margin = margin
        # target_periods already follows the dataset's local sample order.
        self.calendar_ids = target_calendar_ids(windows.target_periods)

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, item):
        history, current, prices = self.windows[item]
        index = self.windows.indices[item]
        target = torch.cat((prices, self.margin[index:index + 1]))
        return history, current, self.latest[index], self.calendar_ids[item], target


def fit_scale(values):
    center = np.median(values, axis=0)
    width = np.diff(np.percentile(values, (25, 75), axis=0), axis=0)[0]
    width = np.where(width == 0, values.std(axis=0), width)
    return center, np.where(width == 0, 1.0, width)


def run_epoch(model, loader, device, loss_fn, optimizer=None, margin_boundary=None, ema=None):
    model.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for batch in loader:
            history, current, latest, calendar_ids, target = (value.to(device) for value in batch)
            predicted = model(history, current, latest, calendar_ids)
            # Four price errors count together as one task. Margin has equal task weight.
            if margin_boundary is None:
                margin_loss = loss_fn(predicted[:, 4], target[:, 4])
            else:
                center, width, gain = margin_boundary
                distance_mw = (target[:, 4] * width + center).abs()
                weights = 1 + gain * torch.exp(-distance_mw / 300)
                errors = nn.functional.huber_loss(predicted[:, 4], target[:, 4],
                                                  delta=loss_fn.delta, reduction="none")
                margin_loss = (errors * weights).mean()
            loss = loss_fn(predicted[:, :4], target[:, :4]) + margin_loss
            if optimizer is not None:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                if ema is not None:
                    ema.update_parameters(model)
            total += loss.item() * len(target)
    return total / len(loader.dataset)


def latest_features(frame):
    latest = frame[[f"{name}_0p5h" for name in SIGNALS]].to_numpy()
    prior = frame[[f"{name}_1h" for name in SIGNALS]].to_numpy()
    return np.column_stack((latest, latest - prior))


def normalize(values, center, width):
    return torch.tensor((values - center) / width, dtype=torch.float32)


def build_model(config, columns, latest_count, device):
    settings = {key: value for key, value in config["model"].items() if key != "name"}
    # Select the continuous target features by name rather than by column position.
    market_columns = [i for i, name in enumerate(columns) if name not in CALENDAR_COLUMNS]
    return SharedForecaster(len(columns), latest_count, market_columns=market_columns,
                            **settings).to(device)


def make_optimizer(model, settings):
    return torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                             weight_decay=settings["weight_decay"])


def predict(model, loader, device):
    model.eval()
    with torch.no_grad():
        return np.concatenate([
            model(*(value.to(device) for value in batch[:-1])).cpu().numpy()
            for batch in loader
        ])


def save_ema_comparison(out, periods, actual, raw_prices, ema_prices, ema_margin,
                        margin_truth, thresholds, raw_gate, ema_gate, details):
    frame = pd.DataFrame({"period_sgt": periods, "predicted_capacity_margin_mw": ema_margin,
                          "margin_expert_activated": ema_gate})
    rows = []
    for k, name in enumerate(PRICE_COLUMNS):
        frame[f"actual_{name}"] = actual[:, k]
        frame[f"baseline_{name}"] = raw_prices[:, k]
        frame[f"predicted_{name}"] = ema_prices[:, k]
        spike = actual[:, k] >= thresholds[k]
        for method, prices, gate in (("Raw weights", raw_prices, raw_gate), ("EMA weights", ema_prices, ema_gate)):
            error = prices[:, k] - actual[:, k]
            rows.append({"split": "test", "market": name, "method": method,
                         "mae_sgd_mwh": np.abs(error).mean(),
                         "rmse_sgd_mwh": np.sqrt(np.mean(error**2)),
                         "spike_mae_sgd_mwh": np.abs(error[spike]).mean(),
                         "train_p99_threshold": thresholds[k],
                         "caught": int((margin_truth & gate).sum()),
                         "false_alarms": int((~margin_truth & gate).sum())})
    report = out / "ema_comparison"
    report.mkdir(exist_ok=True)
    frame.to_csv(report / "test_predictions.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(report / "metrics.csv", index=False)
    (report / "settings.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


def refit_november(config, raw, margin, scales, best_epoch, device, out, margin_gain=0.0, *,
                   scarcity_threshold_mw=0.0):
    """Refit once on eligible July–October labels and predict each November period."""
    training = config["training"]
    time = pd.to_datetime(raw.period_sgt, utc=True).dt.tz_convert("Asia/Singapore")
    future = make_november_inputs(scales)
    expected = pd.date_range("2026-11-01", "2026-12-01", freq="30min",
                             inclusive="left", tz="Asia/Singapore")
    if not pd.DatetimeIndex(future.period_sgt).equals(expected):
        raise ValueError("Expected all 1,440 November target periods")
    first_decision = expected[0] - pd.Timedelta(hours=scales["forecast_lead_hours"])
    window = scales["history_window_steps"]
    if time.iloc[-1] + pd.Timedelta(minutes=30) != expected[0]:
        raise ValueError("Historical inputs do not end immediately before November")
    fit = np.flatnonzero(time + pd.Timedelta(minutes=30) <= first_decision)
    fit = fit[fit >= window]

    columns = list(scales["input_columns"])
    raw = raw.assign(forecast_net_demand_mw=raw.forecast_load_mw_1h - raw.forecast_solar_mw_1h)
    x = raw[columns].to_numpy(dtype=float)
    prices = raw[list(PRICE_COLUMNS)].to_numpy(dtype=float)
    latest = latest_features(raw)
    x_center, x_width = fit_scale(x[:fit[-1] + 1])
    if "is_weekend" in columns:
        weekend = columns.index("is_weekend")
        if np.quantile(x[:fit[-1] + 1, weekend], 0.25) == np.quantile(x[:fit[-1] + 1, weekend], 0.75):
            x_width[weekend] = 1.0
    y_center = np.median(prices[fit], axis=0)
    y_width = np.diff(np.percentile(prices[fit], (25, 75), axis=0), axis=0)[0]
    y_width[y_width == 0] = 1.0
    latest_center, latest_width = fit_scale(latest[fit])
    margin_center, margin_width = fit_scale(margin[fit])
    windows = PriceWindows((x - x_center) / x_width,
                           np.arcsinh((prices - y_center) / y_width), fit, window, time)
    loader = DataLoader(JointWindows(windows, normalize(latest, latest_center, latest_width),
                                     normalize(margin, margin_center, margin_width)),
                        batch_size=training["batch_size"], shuffle=True)
    torch.manual_seed(training["seed"])
    model = build_model(config, columns, latest.shape[1], device)
    optimizer = make_optimizer(model, training)
    loss_fn = nn.HuberLoss(delta=training["huber_delta"])
    losses = []
    boundary = (float(margin_center), float(margin_width), margin_gain) if margin_gain else None
    for epoch in range(1, best_epoch + 1):
        loss = run_epoch(model, loader, device, loss_fn, optimizer, boundary)
        losses.append({"epoch": epoch, "train_huber": loss})
        if epoch == 1 or epoch % 10 == 0 or epoch == best_epoch:
            print(f"November refit {epoch:03d}/{best_epoch} train {loss:.4f}", flush=True)

    joined = normalize(np.concatenate([x[-window:], future[columns].to_numpy()]), x_center, x_width)
    updates = normalize(latest_features(future), latest_center, latest_width)
    calendar_ids = target_calendar_ids(future.period_sgt)
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(future), 128):
            stop = min(start + 128, len(future))
            indices = range(start, stop)
            history = torch.stack([joined[i:i + window] for i in indices]).to(device)
            current = joined[start + window:stop + window].to(device)
            outputs.append(model(history, current, updates[start:stop].to(device),
                                 calendar_ids[start:stop].to(device)).cpu().numpy())
    prediction = np.concatenate(outputs)
    base = y_center + y_width * np.sinh(prediction[:, :4])
    predicted_margin = prediction[:, 4] * margin_width + margin_center
    severe_prices = np.median(prices[fit][margin[fit] < 0], axis=0)
    final, triggered = adjust_prices(base, predicted_margin, severe_prices,
                                     threshold_mw=scarcity_threshold_mw)
    if not np.isfinite(final).all() or not np.isfinite(predicted_margin).all():
        raise ValueError("November contains non-finite model predictions")
    forecast = pd.DataFrame(final, columns=PRICE_COLUMNS)
    forecast.insert(0, "period_sgt", expected)
    forecast.to_csv(out / "november_predictions.csv", index=False)
    forecast.assign(predicted_capacity_margin_mw=predicted_margin,
                    margin_expert_activated=triggered).to_csv(out / "november_diagnostics.csv", index=False)
    torch.save(model.state_dict(), out / "november_model.pt")
    pd.DataFrame(losses).to_csv(out / "november_refit_loss.csv", index=False)
    metadata = {"fit_samples": len(fit), "epochs": best_epoch, "input_columns": columns,
                "model": config["model"],
                "scarcity_threshold_mw": scarcity_threshold_mw,
                "history_window_steps": window, "training_last_period": str(time.iloc[fit[-1]]),
                "first_november_decision": str(first_decision), "triggers": int(triggered.sum()),
                "x_median": x_center.tolist(), "x_scale": x_width.tolist(),
                "y_median": y_center.tolist(), "y_scale": y_width.tolist(),
                "latest_median": latest_center.tolist(), "latest_scale": latest_width.tolist(),
                "margin_center": float(margin_center), "margin_scale": float(margin_width),
                "scarcity_prices": severe_prices.tolist()}
    (out / "november_model_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved {len(forecast):,} November periods and four prices to {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-name", default="shared_price_margin")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, help="Override the training seed for a controlled experiment")
    parser.add_argument("--calendar-fusion", choices=CALENDAR_FUSIONS,
                        help="Override the calendar architecture for a new experiment")
    parser.add_argument("--scarcity-threshold-mw", type=float,
                        help="Set the forecast-margin switch threshold in MW (default: 0)")
    parser.add_argument("--deterministic", action="store_true",
                        help="Require deterministic PyTorch operations within this environment")
    parser.add_argument("--margin-near-zero-weight", type=float, default=0.0,
                        help="Extra training weight for margin labels near the 0 MW switch")
    parser.add_argument("--ema-decay", type=float, help="Compare step-wise EMA with the raw checkpoint on October")
    parser.add_argument("--backtest-only", action="store_true")
    parser.add_argument("--refit-only", action="store_true",
                        help="Run only the November refit using the saved selected epoch")
    parser.add_argument("--validation-start", help="Custom date for a historical validation fold")
    parser.add_argument("--test-start", help="First target date for a historical test fold")
    parser.add_argument("--test-end", help="Exclusive end date for a historical test fold")
    args = parser.parse_args()
    if any((args.validation_start, args.test_start, args.test_end)) and (
        not args.backtest_only or args.refit_only
    ):
        parser.error("Custom dates require --backtest-only")
    if args.ema_decay is not None and (not 0 < args.ema_decay < 1 or not args.backtest_only
                                       or args.refit_only):
        parser.error("--ema-decay requires --backtest-only and a decay strictly between zero and one")
    if not np.isfinite(args.margin_near_zero_weight) or args.margin_near_zero_weight < 0:
        parser.error("--margin-near-zero-weight must be finite and nonnegative")
    if args.refit_only and args.calendar_fusion is not None:
        parser.error("--refit-only uses the architecture saved by the backtest")
    if args.scarcity_threshold_mw is not None and not np.isfinite(args.scarcity_threshold_mw):
        parser.error("--scarcity-threshold-mw must be finite")
    if args.refit_only and args.scarcity_threshold_mw is not None:
        parser.error("--refit-only uses the scarcity threshold saved by the backtest")
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    config = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    if args.calendar_fusion is not None:
        config["model"]["calendar_fusion"] = args.calendar_fusion
    out = HERE / "outputs" / args.run_name
    training = config["training"]
    scarcity_threshold_mw = 0.0 if args.scarcity_threshold_mw is None else args.scarcity_threshold_mw
    if args.seed is not None:
        training["seed"] = args.seed
    if args.refit_only:
        settings = json.loads((out / "settings.json").read_text(encoding="utf-8"))
        training["seed"] = settings.get("seed", training["seed"])
        scarcity_threshold_mw = settings.get("scarcity_threshold_mw", 0.0)
        # Resolve the saved architecture before choosing continuous input columns.
        config["model"].update(settings.get("model", {"calendar_fusion": "baseline"}))
    calendar_fusion = config["model"].get("calendar_fusion", "baseline")
    if calendar_fusion not in CALENDAR_FUSIONS:
        parser.error(f"model.calendar_fusion must be one of {', '.join(CALENDAR_FUSIONS)}")
    torch.manual_seed(training["seed"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available in this Python environment")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    out.mkdir(parents=True, exist_ok=True)

    original, scales = make_dataloaders(validation_start=args.validation_start,
                                        test_start=args.test_start, test_end=args.test_end,
                                        include_calendar_columns=calendar_fusion not in MARKET_ONLY_MODES)
    windows = {split: loader.dataset for split, loader in original.items()}
    fit = windows["train"].indices
    margin = read_margins()
    raw = pd.read_csv(WIDE_CSV)
    order = pd.to_datetime(raw.period_sgt, utc=True)
    if not order.is_unique or not order.is_monotonic_increasing:
        raise ValueError("The saved forecast table must be in chronological order")
    for window in windows.values():
        if not order.iloc[window.indices].reset_index(drop=True).equals(
            pd.to_datetime(window.target_periods, utc=True)
        ):
            raise ValueError("Latest forecast rows do not match the training windows")
    if args.refit_only:
        refit_november(config, raw, margin, scales, settings["best_epoch"], device, out,
                       settings.get("margin_near_zero_weight", 0.0),
                       scarcity_threshold_mw=scarcity_threshold_mw)
        return
    latest = latest_features(raw)
    latest_center, latest_width = fit_scale(latest[fit])
    margin_center, margin_width = fit_scale(margin[fit])
    latest = torch.tensor((latest - latest_center) / latest_width, dtype=torch.float32)
    margin_scaled = torch.tensor((margin - margin_center) / margin_width, dtype=torch.float32)
    loaders = {
        split: DataLoader(JointWindows(window, latest, margin_scaled),
                          batch_size=training["batch_size"], shuffle=split == "train")
        for split, window in windows.items()
    }
    model = build_model(config, scales["input_columns"], latest.shape[1], device)
    optimizer = make_optimizer(model, training)
    loss_fn = nn.HuberLoss(delta=training["huber_delta"])
    ema = (AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay))
           if args.ema_decay is not None else None)
    ema_warmup = 5
    best_ema_loss, best_ema_epoch = float("inf"), 0
    records = []
    best_loss, best_epoch = float("inf"), 0
    gain = args.margin_near_zero_weight
    boundary = (float(margin_center), float(margin_width), gain) if gain else None
    started = perf_counter()
    print(f"Training one shared model on {device} (calendar: {model.calendar_fusion}, "
          f"scarcity threshold: {scarcity_threshold_mw:+g} MW)", flush=True)
    for epoch in range(1, training["max_epochs"] + 1):
        active_ema = ema if epoch > ema_warmup else None
        train_loss = run_epoch(model, loaders["train"], device, loss_fn, optimizer, boundary, active_ema)
        valid_loss = run_epoch(model, loaders["valid"], device, loss_fn)
        row = {"epoch": epoch, "train_huber": train_loss, "valid_huber": valid_loss}
        if active_ema is not None:
            # The second validation iterator must not shift the next training shuffle.
            with torch.random.fork_rng(devices=[]):
                ema_loss = run_epoch(ema, loaders["valid"], device, loss_fn)
            row["ema_valid_huber"] = ema_loss
            if ema_loss < best_ema_loss:
                best_ema_loss, best_ema_epoch = ema_loss, epoch
                torch.save(ema.module.state_dict(), out / "best_ema_model.pt")
        records.append(row)
        if valid_loss < best_loss:
            best_loss, best_epoch = valid_loss, epoch
            torch.save(model.state_dict(), out / "best_model.pt")
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch:03d} train {train_loss:.4f} valid {valid_loss:.4f}", flush=True)
        if epoch - best_epoch >= training["early_stopping_patience"]:
            break
    elapsed = perf_counter() - started
    pd.DataFrame(records).to_csv(out / "loss_history.csv", index=False)
    model.load_state_dict(torch.load(out / "best_model.pt", map_location=device, weights_only=True))
    prediction = predict(model, loaders["test"], device)
    fit_prices = scales["inverse_prices"](windows["train"].targets[fit].numpy())
    test = windows["test"].indices
    actual = scales["inverse_prices"](windows["test"].targets[test].numpy())
    base = scales["inverse_prices"](prediction[:, :4])
    predicted_margin = prediction[:, 4] * margin_width + margin_center
    fit_scarce = margin[fit] < 0
    severe_prices = np.median(fit_prices[fit_scarce], axis=0) if fit_scarce.any() else None
    final, triggered = adjust_prices(base, predicted_margin, severe_prices,
                                     threshold_mw=scarcity_threshold_mw)

    periods = windows["test"].target_periods
    result = pd.DataFrame({"period_sgt": periods,
                           "predicted_capacity_margin_mw": predicted_margin,
                           "margin_expert_activated": triggered})
    rows = []
    for k, market in enumerate(PRICE_COLUMNS):
        observed = actual[:, k]
        previous = base[:, k]
        result[f"actual_{market}"] = observed
        result[f"baseline_{market}"] = previous
        result[f"predicted_{market}"] = final[:, k]
        p99 = np.percentile(fit_prices[:, k], 99)
        spike = observed >= p99
        comparison = "Shared TCN without scarcity switch"
        for method, values in ((comparison, previous), ("Shared TCN", final[:, k])):
            error = values - observed
            rows.append({"split": "test", "method": method, "market": market,
                         "mae_sgd_mwh": np.abs(error).mean(),
                         "rmse_sgd_mwh": np.sqrt(np.mean(error**2)),
                         "spike_mae_sgd_mwh": np.abs(error[spike]).mean() if spike.any() else np.nan,
                         "train_p99_threshold": p99})
    result.to_csv(out / "test_predictions.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "metrics.csv", index=False)
    scarce = margin[test] < 0
    details = {"device": str(device), "torch_version": str(torch.__version__),
               "model": config["model"],
               "scarcity_threshold_mw": scarcity_threshold_mw,
               "input_columns": list(scales["input_columns"]),
               "training_last_period": scales["training_last_period"],
               "validation_start": scales["validation_start"], "test_start": scales["test_start"],
               "price_iqr": scales["y_scale"].tolist(),
               "scarcity_prices": severe_prices.tolist() if severe_prices is not None else None,
               "seed": training["seed"], "training_seconds": elapsed, "epochs": len(records),
               "deterministic": args.deterministic, "margin_near_zero_weight": gain,
               "best_epoch": best_epoch, "trainable_parameters": sum(p.numel() for p in model.parameters()),
               "true_scarce_periods": int(scarce.sum()),
               "scarcity_prices_available": severe_prices is not None,
               "caught": int((scarce & triggered).sum()),
               "false_alarms": int((~scarce & triggered).sum())}
    (out / "settings.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(summary.to_string(index=False), flush=True)
    print(json.dumps(details, indent=2), flush=True)
    if ema is not None:
        if not best_ema_epoch:
            raise RuntimeError("Training ended before EMA warmup completed")
        ema.module.load_state_dict(torch.load(out / "best_ema_model.pt", map_location=device,
                                             weights_only=True))
        ema_prediction = predict(ema.module, loaders["test"], device)
        ema_prices = scales["inverse_prices"](ema_prediction[:, :4])
        ema_margin = ema_prediction[:, 4] * margin_width + margin_center
        ema_final, ema_gate = adjust_prices(ema_prices, ema_margin, severe_prices,
                                           threshold_mw=scarcity_threshold_mw)
        save_ema_comparison(out, periods, actual, final, ema_final, ema_margin, scarce,
                            np.percentile(fit_prices, 99, axis=0), triggered, ema_gate,
                            dict(details, ema_decay=args.ema_decay, ema_warmup_epochs=ema_warmup,
                                 best_ema_epoch=best_ema_epoch, best_ema_valid_huber=best_ema_loss))
    if not args.backtest_only:
        refit_november(config, raw, margin, scales, best_epoch, device, out, gain,
                       scarcity_threshold_mw=scarcity_threshold_mw)


if __name__ == "__main__":
    main()
