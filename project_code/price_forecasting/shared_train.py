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

from dataset_preprocessing import PRICE_COLUMNS
from margin_expert import adjust_prices, read_margins
from models.tcn import TCNPriceForecaster
from train import HERE, WIDE_CSV, PriceWindows, make_dataloaders, make_november_inputs


SIGNALS = ("forecast_load_mw", "forecast_solar_mw", "known_outage_mw_at_issue")


class SharedForecaster(TCNPriceForecaster):
    """One history encoder, four price heads and one capacity margin head."""

    def __init__(self, features, latest_features, channels, levels, kernel_size, dropout, head_hidden):
        super().__init__(features, features, channels, levels, kernel_size, dropout,
                         head_hidden, n_outputs=5)
        self.heads[0] = nn.Sequential(nn.Linear(channels + features + latest_features, head_hidden),
                                      nn.ReLU(), nn.Linear(head_hidden, 1))

    def forward(self, history, current, latest):
        context = self.tcn(history.transpose(1, 2))[:, :, -1]
        shared = torch.cat((context, current), dim=1)
        energy = self.heads[0](torch.cat((shared, latest), dim=1))
        return torch.cat([energy, *(head(shared) for head in self.heads[1:])], dim=1)


class JointWindows(Dataset):
    def __init__(self, windows, latest, margin):
        self.windows = windows
        self.latest = latest
        self.margin = margin

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, item):
        history, current, prices = self.windows[item]
        index = self.windows.indices[item]
        return history, current, self.latest[index], torch.cat((prices, self.margin[index:index + 1]))


def fit_scale(values):
    center = np.median(values, axis=0)
    width = np.diff(np.percentile(values, (25, 75), axis=0), axis=0)[0]
    width = np.where(width == 0, values.std(axis=0), width)
    return center, np.where(width == 0, 1.0, width)


def run_epoch(model, loader, device, loss_fn, optimizer=None, margin_boundary=None, ema=None):
    model.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for history, current, latest, target in loader:
            history, current, latest, target = (value.to(device) for value in (history, current, latest, target))
            predicted = model(history, current, latest)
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


def build_model(config, features, latest_count, device):
    return SharedForecaster(features, latest_count, **{
        k: v for k, v in config["model"].items() if k != "name"
    }).to(device)


def make_optimizer(model, settings):
    return torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"],
                             weight_decay=settings["weight_decay"])


def predict(model, loader, device):
    model.eval()
    with torch.no_grad():
        return np.concatenate([
            model(history.to(device), current.to(device), update.to(device)).cpu().numpy()
            for history, current, update, _ in loader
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


def refit_november(config, raw, margin, scales, best_epoch, device, out, margin_gain=0.0):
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
    model = build_model(config, len(columns), latest.shape[1], device)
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
    model.eval()
    outputs = []
    with torch.no_grad():
        for start in range(0, len(future), 128):
            indices = range(start, min(start + 128, len(future)))
            history = torch.stack([joined[i:i + window] for i in indices]).to(device)
            current = joined[[i + window for i in indices]].to(device)
            outputs.append(model(history, current, updates[list(indices)].to(device)).cpu().numpy())
    prediction = np.concatenate(outputs)
    base = y_center + y_width * np.sinh(prediction[:, :4])
    predicted_margin = prediction[:, 4] * margin_width + margin_center
    severe_prices = np.median(prices[fit][margin[fit] < 0], axis=0)
    final, triggered = adjust_prices(base, predicted_margin, severe_prices)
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
    parser.add_argument("--deterministic", action="store_true",
                        help="Require deterministic PyTorch operations within this environment")
    parser.add_argument("--margin-near-zero-weight", type=float, default=0.0,
                        help="Extra training weight for margin labels near the 0 MW switch")
    parser.add_argument("--ema-decay", type=float, help="Compare step-wise EMA with the raw checkpoint on October")
    parser.add_argument("--backtest-only", action="store_true")
    parser.add_argument("--refit-only", action="store_true",
                        help="Run only the November refit using the saved selected epoch")
    args = parser.parse_args()
    if args.ema_decay is not None and (not 0 < args.ema_decay < 1 or not args.backtest_only
                                       or args.refit_only):
        parser.error("--ema-decay requires --backtest-only and a decay strictly between zero and one")
    if not np.isfinite(args.margin_near_zero_weight) or args.margin_near_zero_weight < 0:
        parser.error("--margin-near-zero-weight must be finite and nonnegative")
    if args.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
    config = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    training = config["training"]
    if args.seed is not None:
        training["seed"] = args.seed
    torch.manual_seed(training["seed"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is not available in this Python environment")
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if args.device == "auto" else args.device)
    out = HERE / "outputs" / args.run_name
    out.mkdir(parents=True, exist_ok=True)

    original, scales = make_dataloaders(forecast_lead_hours=1.0)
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
        settings = json.loads((out / "settings.json").read_text(encoding="utf-8"))
        training["seed"] = settings.get("seed", training["seed"])
        refit_november(config, raw, margin, scales, settings["best_epoch"], device, out,
                       settings.get("margin_near_zero_weight", 0.0))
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
    model = build_model(config, len(scales["input_columns"]), latest.shape[1], device)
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
    print(f"Training one shared model on {device}", flush=True)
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
    severe_prices = np.median(fit_prices[margin[fit] < 0], axis=0)
    final, triggered = adjust_prices(base, predicted_margin, severe_prices)

    reference_path = HERE / "outputs" / "combined_forecast" / "test_predictions.csv"
    reference = pd.read_csv(reference_path) if reference_path.is_file() else None
    periods = windows["test"].target_periods
    if reference is not None:
        labels = reference[[f"actual_{market}" for market in PRICE_COLUMNS]]
        if (not pd.to_datetime(reference.period_sgt, utc=True).equals(pd.to_datetime(periods, utc=True))
                or not np.allclose(labels, actual, rtol=0, atol=0.001)):
            print("Skipping the saved three-model comparison because October targets differ.", flush=True)
            reference = None
    result = pd.DataFrame({"period_sgt": periods,
                           "predicted_capacity_margin_mw": predicted_margin,
                           "margin_expert_activated": triggered})
    rows = []
    for k, market in enumerate(PRICE_COLUMNS):
        observed = actual[:, k]
        previous = base[:, k] if reference is None else reference[f"predicted_{market}"].to_numpy()
        result[f"actual_{market}"] = observed
        result[f"baseline_{market}"] = previous
        result[f"predicted_{market}"] = final[:, k]
        p99 = np.percentile(fit_prices[:, k], 99)
        spike = observed >= p99
        comparison = "Shared TCN without scarcity switch" if reference is None else "Three-model baseline"
        for method, values in ((comparison, previous), ("Shared TCN", final[:, k])):
            error = values - observed
            rows.append({"split": "test", "method": method, "market": market,
                         "mae_sgd_mwh": np.abs(error).mean(),
                         "rmse_sgd_mwh": np.sqrt(np.mean(error**2)),
                         "spike_mae_sgd_mwh": np.abs(error[spike]).mean(),
                         "train_p99_threshold": p99})
    result.to_csv(out / "test_predictions.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "metrics.csv", index=False)
    scarce = margin[test] < 0
    details = {"device": str(device), "torch_version": str(torch.__version__),
               "seed": training["seed"], "training_seconds": elapsed, "epochs": len(records),
               "deterministic": args.deterministic, "margin_near_zero_weight": gain,
               "best_epoch": best_epoch, "trainable_parameters": sum(p.numel() for p in model.parameters()),
               "true_scarce_periods": int(scarce.sum()),
               "caught": int((scarce & triggered).sum()),
               "false_alarms": int((~scarce & triggered).sum()), "reference_available": reference is not None}
    if reference is not None:
        prior_trigger = reference.margin_expert_activated.to_numpy(dtype=bool)
        details.update(baseline_caught=int((scarce & prior_trigger).sum()),
                       baseline_false_alarms=int((~scarce & prior_trigger).sum()))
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
        ema_final, ema_gate = adjust_prices(ema_prices, ema_margin, severe_prices)
        save_ema_comparison(out, periods, actual, final, ema_final, ema_margin, scarce,
                            np.percentile(fit_prices, 99, axis=0), triggered, ema_gate,
                            dict(details, ema_decay=args.ema_decay, ema_warmup_epochs=ema_warmup,
                                 best_ema_epoch=best_ema_epoch, best_ema_valid_huber=best_ema_loss))
    if not args.backtest_only:
        refit_november(config, raw, margin, scales, best_epoch, device, out, gain)


if __name__ == "__main__":
    main()
