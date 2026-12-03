from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1] / "outputs"
names = ["margin_tcn_expert_2p5m", "margin_lead_1h", "margin_lead_0p5"]
labels = ["2 versions (2h)", "3 versions (1h)", "4 versions (0.5h)"]
colors = ["#64748b", "#c77b25", "#087a73"]
runs = [pd.read_csv(root / name / "test_predictions.csv") for name in names]
out = root / "forecast_vintage_comparison"
out.mkdir(exist_ok=True)
thresholds = pd.read_csv(root / names[0] / "metrics.csv").query(
    "split == 'test' and method == 'TCN_plus_margin'"
).set_index("market").train_p99_threshold
markets = list(thresholds.index)
actual_columns = ["actual_" + market for market in markets]
for frame in runs[1:]:
    if not frame.period_sgt.equals(runs[0].period_sgt):
        raise ValueError("October target timestamps differ")
    if not np.allclose(frame[actual_columns], runs[0][actual_columns], atol=0.001, rtol=0):
        raise ValueError("October price labels differ beyond inverse-scaling roundoff")
rows = []
fig, axes = plt.subplots(2, 4, figsize=(13, 6), layout="constrained")
wave, wave_axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True, layout="constrained")
times = pd.to_datetime(runs[0].period_sgt)
day = times.dt.day.eq(13) & times.dt.month.eq(10)
for i, market in enumerate(markets):
    actual = runs[0]["actual_" + market]
    spike = actual >= thresholds[market]
    title = market.split("_")[0].title()
    wave_axes[i].plot(times[day], actual[day], color="#172432", lw=2, label="Actual")
    for label, color, frame in zip(labels, colors, runs):
        prediction = frame["predicted_" + market]
        error = (prediction - actual).abs()
        rows.append(dict(market=title, version=label, mae=error.mean(),
                         spike_mae=error[spike].mean(), spike_n=spike.sum(),
                         spike_threshold=thresholds[market]))
        wave_axes[i].plot(times[day], prediction[day], color=color, label=label, alpha=.85)
    wave_axes[i].set_ylabel(title)
    wave_axes[i].grid(alpha=.2)
    axes[0, i].set_title(title)
    for j, key in enumerate(("mae", "spike_mae")):
        ax = axes[j, i]
        values = [row[key] for row in rows[-3:]]
        bars = ax.bar(["2", "3", "4"], values, color=colors)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=3)
        ax.set_ylim(0, max(values) * 1.2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
        if i == 0:
            ax.set_ylabel(("Overall MAE", "Spike MAE")[j] + "\nS$/MWh equivalent")
        if j == 1:
            ax.set_xlabel("Forecast versions")
fig.suptitle("October 2026 | Same evaluation periods and spike thresholds")
wave.suptitle("13 October 2026 | Actual vs. two, three and four forecast versions")
wave_axes[0].legend(ncol=4)
wave_axes[-1].set_xlabel("Singapore time")
fig.savefig(out / "metrics_by_vintage.png", dpi=160)
wave.savefig(out / "october_13_waveforms.png", dpi=160)
result = pd.DataFrame(rows)
result.to_csv(out / "metrics_shared_thresholds.csv", index=False)
print(result.round(3).to_string(index=False))
