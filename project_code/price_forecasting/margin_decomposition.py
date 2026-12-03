"""Retrospective two-head TCN: available supply minus corrected net demand.

The two historical labels are implied available supply (realized margin plus
realized net demand) and the two-hour net-demand forecast error. At inference
only published forecast features enter the TCN. This is an ablation, not the
November submission pipeline.
"""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from dataset_preprocessing import PRICE_COLUMNS
from margin_expert import HERE, MARGIN_CSV, WIDE_CSV, adjust_prices
from train import PriceWindows, TCNPriceForecaster, make_dataloaders


def predict(model, x, indices, window, target_center, target_scale, forecast_net):
    model.eval()
    estimates = []
    with torch.no_grad():
        for start in range(0, len(indices), 128):
            ids = indices[start:start + 128]
            history = torch.tensor(np.stack([x[i-window:i] for i in ids]), dtype=torch.float32)
            current = torch.tensor(x[ids], dtype=torch.float32)
            estimates.append(model(history, current).numpy())
    components = np.concatenate(estimates) * target_scale + target_center
    return components[:, 0] - forecast_net[indices] - components[:, 1]


def main() -> None:
    out = HERE / "outputs" / "margin_decomposed"
    base = HERE / "outputs" / "split_2p5m_0p5m"
    out.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    torch.manual_seed(config["training"]["seed"])
    torch.set_num_threads(min(4, torch.get_num_threads()))
    loaders, scales = make_dataloaders()
    train_indices = loaders["train"].dataset.indices
    x = loaders["train"].dataset.features.numpy()
    raw = pd.read_csv(WIDE_CSV)
    clearing = pd.read_csv(MARGIN_CSV, usecols=["period_sgt", "net_demand_mw",
                                                "raw_capacity_margin_mw"])
    if not pd.to_datetime(raw.period_sgt, utc=True).equals(
            pd.to_datetime(clearing.period_sgt, utc=True)):
        raise ValueError("Forecast and clearing rows are not aligned")
    forecast_net = (raw.forecast_load_mw_2h - raw.forecast_solar_mw_2h).to_numpy()
    realized_net = clearing.net_demand_mw.to_numpy()
    actual_margin = clearing.raw_capacity_margin_mw.to_numpy()
    # Supply is retrospective only; its future value is predicted, never read.
    components = np.column_stack((actual_margin + realized_net,
                                  realized_net - forecast_net))
    center = np.median(components[train_indices], axis=0)
    scale = np.subtract(*np.percentile(components[train_indices], [75, 25], axis=0))
    # Implied supply is piecewise constant with sub-MW rounding noise: its
    # training IQR is about 0.0006 MW. Treat that as degenerate and use the
    # training standard deviation so genuine outage changes remain learnable.
    for j in range(2):
        if scale[j] < 1.0:
            scale[j] = np.std(components[train_indices, j]) or 1.0
    scaled = (components - center) / scale
    time = pd.to_datetime(raw.period_sgt, utc=True).dt.tz_convert("Asia/Singapore")
    datasets = {split: PriceWindows(x, scaled, loaders[split].dataset.indices,
                                     loaders["train"].dataset.window, time)
                for split in ("train", "valid", "test")}
    n_features = x.shape[1]
    model = TCNPriceForecaster(n_features, n_features, n_outputs=2, **{
        key: value for key, value in config["model"].items() if key != "name"
    })
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["training"]["learning_rate"],
                                  weight_decay=config["training"]["weight_decay"])
    best_loss, best_epoch, patience = float("inf"), 0, 0
    records = []
    for epoch in range(1, config["training"]["max_epochs"] + 1):
        losses = {}
        for split in ("train", "valid"):
            model.train(split == "train")
            loader = DataLoader(datasets[split], batch_size=config["training"]["batch_size"],
                                shuffle=split == "train")
            total = 0.0
            for history, current, target in loader:
                with torch.set_grad_enabled(split == "train"):
                    loss = F.huber_loss(model(history, current), target,
                                        delta=config["training"]["huber_delta"])
                    if split == "train":
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                total += loss.item() * len(target)
            losses[split] = total / len(datasets[split])
        records.append({"epoch": epoch, "train_huber": losses["train"],
                        "valid_huber": losses["valid"]})
        if losses["valid"] < best_loss:
            best_loss, best_epoch, patience = losses["valid"], epoch, 0
            torch.save(model.state_dict(), out / "best_model.pt")
        else:
            patience += 1
            if patience >= config["training"]["early_stopping_patience"]:
                break
        if epoch % 10 == 0 or patience == 0:
            print(f"decomposed epoch {epoch:03d} train {losses['train']:.4f} "
                  f"valid {losses['valid']:.4f}", flush=True)
    pd.DataFrame(records).to_csv(out / "loss_history.csv", index=False)
    model.load_state_dict(torch.load(out / "best_model.pt", map_location="cpu",
                                     weights_only=True))
    train_y = scales["inverse_prices"](
        loaders["train"].dataset.targets[train_indices].numpy())
    severe = np.median(train_y[actual_margin[train_indices] < 0], axis=0)
    thresholds = np.percentile(train_y, 99, axis=0)
    metrics = []
    for split in ("valid", "test"):
        dataset = datasets[split]
        idx = dataset.indices
        baseline = pd.read_csv(base / f"{split}_predictions.csv")
        if not pd.to_datetime(baseline.period_sgt, utc=True).equals(
                pd.to_datetime(dataset.target_periods, utc=True)):
            raise ValueError("Prediction periods differ")
        predicted_margin = predict(model, x, idx, dataset.window, center, scale, forecast_net)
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
                                "margin_mae_mw": np.abs(predicted_margin - actual_margin[idx]).mean(),
                                "activated_n": int(triggered.sum()),
                                "activated_true_negative_margin_n": int((triggered & (actual_margin[idx] < 0)).sum()),
                                "activated_nonnegative_margin_n": int((triggered & (actual_margin[idx] >= 0)).sum())})
        result.to_csv(out / f"{split}_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    (out / "settings.json").write_text(json.dumps({
        "heads": ["implied_available_supply_mw", "realized_minus_forecast_net_demand_mw"],
        "target_center": center.tolist(), "target_scale": scale.tolist(),
        "best_epoch": best_epoch, "training_last_period": scales["training_last_period"],
    }, indent=2), encoding="utf-8")
    subprocess.run([sys.executable, str(HERE / "plot_results.py"), str(out),
                    "margin_expert"], check=True)
    print(f"Saved decomposed margin experiment to {out}")


if __name__ == "__main__":
    main()
