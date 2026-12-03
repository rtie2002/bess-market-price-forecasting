"""Render paired improvement by market and an October 13 waveform for each seed."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from dataset_preprocessing import PRICE_COLUMNS


MARKETS = ("Energy", "Primary", "Contingency", "Regulation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    default = Path(__file__).resolve().parents[1] / "outputs" / "paired_gpu_comparison"
    parser.add_argument("--results", type=Path, default=default)
    out = parser.parse_args().results
    ratings = pd.read_csv(out / "paired_metrics.csv")
    summary = ratings.groupby(["method", "market"], sort=False)[["mae", "spike_mae"]].agg(["mean", "std"])
    summary.to_csv(out / "mean_and_std.csv")

    figure, axes = plt.subplots(2, 4, figsize=(13.5, 5.6), layout="constrained")
    for col, (market, name) in enumerate(zip(PRICE_COLUMNS, MARKETS)):
        rows = ratings.loc[ratings.market == market]
        axes[0, col].set_title(name)
        for row, metric in enumerate(("mae", "spike_mae")):
            ax = axes[row, col]
            wide = rows.pivot(index="seed", columns="method", values=metric)
            for _, pair in wide.iterrows():
                ax.plot([0, 1], pair[["Separate", "Shared"]], marker="o", alpha=0.55)
            ax.scatter([0, 1], wide[["Separate", "Shared"]].mean(), s=70, marker="D",
                       color="#192738", zorder=3, label="Mean")
            ax.set_xticks([0, 1], ("Separate", "Shared"))
            ax.set_xlim(-0.3, 1.3)
            ax.grid(axis="y", alpha=0.2)
            if col == 0:
                ax.set_ylabel(("Overall MAE", "Spike MAE")[row])
    axes[0, 0].legend(fontsize=8)
    figure.suptitle("October GPU backtest | Paired seeds | Lower error is better")
    figure.savefig(out / "paired_mae.png", dpi=160)
    plt.close(figure)

    for seed in ratings.seed.unique():
        data = pd.read_csv(out / f"seed_{seed}_predictions.csv")
        time = pd.to_datetime(data.period_sgt, utc=True).dt.tz_convert("Asia/Singapore")
        day = time.dt.date == pd.Timestamp("2026-10-13").date()
        figure, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True, layout="constrained")
        for market, name, ax in zip(PRICE_COLUMNS, MARKETS, axes):
            for column, color in (("actual", "#172432"), ("separate", "#cb761f"), ("shared", "#197e92")):
                ax.plot(time[day], data.loc[day, f"{column}_{market}"], color=color, label=column.title())
            ax.set_ylabel(name)
            ax.grid(alpha=0.2)
        axes[0].legend(ncol=3)
        axes[-1].set_xlabel("Singapore time")
        figure.suptitle(f"13 October | GPU seed {seed} | Four market prices")
        figure.savefig(out / f"seed_{seed}_october_13.png", dpi=160)
        plt.close(figure)
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
