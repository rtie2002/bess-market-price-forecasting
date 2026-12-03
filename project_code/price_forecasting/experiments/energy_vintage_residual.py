"""Compare additive and gated 0.5h corrections to the saved 1h Energy model."""

import json

import torch
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from torch import nn

from train import HERE, WIDE_CSV


ENERGY = "energy_price_sgd_mwh"
ACTUAL = f"actual_{ENERGY}"
PREDICTED = f"predicted_{ENERGY}"
BASE = HERE / "outputs" / "margin_lead_1h"
FULL = HERE / "outputs" / "margin_lead_0p5"
OUT = HERE / "outputs" / "energy_vintage_residual"


class Correction(nn.Module):
    """Predict a price correction, optionally scaled by a sample-dependent gate."""

    def __init__(self, n_features: int, gated: bool):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n_features, 16), nn.Tanh())
        self.delta = nn.Linear(16, 1)
        self.gate = nn.Linear(16, 1) if gated else None
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, features):
        hidden = self.encoder(features)
        delta = self.delta(hidden)
        if self.gate is not None:
            delta = delta * torch.sigmoid(self.gate(hidden))
        return delta.squeeze(-1)


def forecasts():
    wide = pd.read_csv(WIDE_CSV).set_index("period_sgt")
    wide.index = pd.to_datetime(wide.index, utc=True)
    features = pd.DataFrame(index=wide.index)
    for signal in ("forecast_load_mw", "forecast_solar_mw", "known_outage_mw_at_issue"):
        features[f"{signal}_latest"] = wide[f"{signal}_0p5h"]
        features[f"{signal}_revision"] = wide[f"{signal}_0p5h"] - wide[f"{signal}_1h"]
    return features


def load_split(folder, split, features):
    frame = pd.read_csv(folder / f"{split}_predictions.csv").set_index("period_sgt")
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame.join(features, validate="one_to_one")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    latest = forecasts()
    train = load_split(BASE, "valid", latest)
    test = load_split(BASE, "test", latest)
    full = load_split(FULL, "test", latest).reindex(test.index)
    if not np.allclose(test[ACTUAL], full[ACTUAL], atol=0.001, rtol=0):
        raise ValueError("The saved October forecasts have different targets")
    if train.index.max() + pd.Timedelta(minutes=30) > test.index.min() - pd.Timedelta(hours=1):
        raise ValueError("Residual training targets are too recent for the first October decision")

    base_metrics = pd.read_csv(BASE / "metrics.csv")
    threshold = float(base_metrics.loc[base_metrics.market.eq(ENERGY), "train_p99_threshold"].iloc[0])
    # The correction is trained for ordinary prices. At inference only the
    # predicted scarcity flag controls whether the correction is applied.
    fit = train.loc[(train[ACTUAL] < threshold) & ~train.margin_expert_activated]
    columns = [*latest.columns, PREDICTED, "predicted_capacity_margin_mw"]
    center = fit[columns].median()
    scale = (fit[columns].quantile(0.75) - fit[columns].quantile(0.25))
    scale = scale.mask(scale.eq(0), fit[columns].std()).replace(0, 1)
    x_train = torch.tensor(((fit[columns] - center) / scale).to_numpy(), dtype=torch.float32)
    x_test = torch.tensor(((test[columns] - center) / scale).to_numpy(), dtype=torch.float32)
    residual = torch.tensor(((fit[ACTUAL] - fit[PREDICTED]) / 20).to_numpy(),
                            dtype=torch.float32)
    if not torch.isfinite(x_train).all() or not torch.isfinite(x_test).all():
        raise ValueError("Missing or non-finite correction inputs")

    protected = test.margin_expert_activated.to_numpy(dtype=bool)
    predictions = {
        "1h base": test[PREDICTED],
        "0.5h direct concat": full[PREDICTED],
        "0.5h price + 1h gate": pd.Series(
            np.where(protected, test[PREDICTED], full[f"baseline_{ENERGY}"]), index=test.index
        ),
    }
    for gated, label in ((False, "Additive correction"), (True, "Gated correction")):
        torch.manual_seed(42)
        model = Correction(len(columns), gated=gated)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
        for _ in range(80):
            optimizer.zero_grad()
            loss = nn.functional.huber_loss(model(x_train), residual)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            delta = 20 * model(x_test).numpy()
        predictions[label] = test[PREDICTED] + np.where(protected, 0, delta)
        assert predictions[label][protected].equals(test[PREDICTED][protected])

    output = test[[ACTUAL, "margin_expert_activated"]].assign(**predictions)
    output.to_csv(OUT / "test_predictions.csv")
    spike = test[ACTUAL] >= threshold
    rows = []
    for label, prediction in predictions.items():
        error = (prediction - test[ACTUAL]).abs()
        rows.append({"method": label, "mae": error.mean(),
                     "ordinary_mae": error[~spike].mean(), "spike_mae": error[spike].mean()})
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "metrics.csv", index=False)
    print(summary.round(3).to_string(index=False))
    (OUT / "settings.json").write_text(json.dumps({
        "fit_rows": len(fit), "fit_start": str(fit.index.min()), "fit_end": str(fit.index.max()),
        "spike_threshold": threshold, "spike_periods": int(spike.sum()),
        "protected_periods": int(test.margin_expert_activated.sum()),
        "fit_protocol": "September predictions from a checkpoint selected on September",
    }, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(1, 3, figsize=(14, 4), layout="constrained")
    for ax, column, title in zip(axes, ("mae", "ordinary_mae", "spike_mae"),
                                 ("All periods", "Ordinary periods", "Spike periods")):
        bars = ax.bar(summary.method, summary[column],
                      color=["#64748b", "#c77b25", "#975c83", "#087a73", "#4959a3"])
        ax.bar_label(bars, fmt="%.2f", padding=3)
        ax.set_ylim(0, summary[column].max() * 1.18)
        ax.tick_params(axis="x", rotation=24)
        ax.set_title(title)
    axes[0].set_ylabel("Energy MAE (S$/MWh)")
    fig.suptitle("October 2026 | Same target periods and spike threshold")
    fig.savefig(OUT / "metrics_comparison.png", dpi=160)

    local = output.tz_convert("Asia/Singapore").loc["2026-10-13"]
    fig, ax = plt.subplots(figsize=(11, 4.5), layout="constrained")
    ax.plot(local.index, local[ACTUAL], label="Actual", lw=2, color="#172432")
    for label in predictions:
        ax.plot(local.index, local[label], label=label)
    ax.set(title="13 October 2026 | Energy", xlabel="Singapore time", ylabel="S$/MWh")
    ax.legend(ncol=3)
    ax.grid(alpha=0.25)
    fig.autofmt_xdate()
    fig.savefig(OUT / "october_13_energy.png", dpi=160)


if __name__ == "__main__":
    main()
