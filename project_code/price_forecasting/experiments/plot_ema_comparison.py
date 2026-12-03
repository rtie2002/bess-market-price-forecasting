"""Summarize the raw and EMA GPU trials and render one waveform per seed."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from dataset_preprocessing import PRICE_COLUMNS


MARKETS = ("Energy", "Primary", "Contingency", "Regulation")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 27, 99])
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1] / "outputs"
    out = root / "shared_gpu_ema_comparison"
    out.mkdir(exist_ok=True)
    tables = []
    for seed in args.seeds:
        run = root / f"shared_gpu_ema_{seed}" / "ema_comparison"
        tables.append(pd.read_csv(run / "metrics.csv").assign(seed=seed))
        frame = pd.read_csv(run / "test_predictions.csv")
        time = pd.to_datetime(frame.period_sgt, utc=True).dt.tz_convert("Asia/Singapore")
        day = time.dt.date == pd.Timestamp("2026-10-13").date()
        fig, axes = plt.subplots(4, 1, figsize=(12, 8), sharex=True, layout="constrained")
        for ax, market, name in zip(axes, PRICE_COLUMNS, MARKETS):
            series = (("actual", "Actual", "#172432"),
                      ("baseline", "Raw weights", "#b46923"),
                      ("predicted", "EMA weights", "#227f90"))
            for prefix, label, color in series:
                ax.plot(time[day], frame.loc[day, f"{prefix}_{market}"], label=label, color=color)
            ax.set_ylabel(name)
            ax.grid(alpha=0.2)
        axes[0].legend(ncol=3)
        axes[-1].set_xlabel("Singapore time")
        fig.suptitle(f"13 October | Raw vs. EMA from the same CUDA training trajectory | Seed {seed}")
        fig.savefig(out / f"seed_{seed}_october_13.png", dpi=160)
        plt.close(fig)
    ratings = pd.concat(tables, ignore_index=True)
    ratings.to_csv(out / "all_metrics.csv", index=False)
    scores = ["mae_sgd_mwh", "spike_mae_sgd_mwh"]
    means = ratings.groupby(["market", "method"], sort=False)[scores].agg(["mean", "std"])
    means.to_csv(out / "mean_and_std.csv")

    fig, axes = plt.subplots(2, 4, figsize=(13.5, 5.7), layout="constrained")
    for col, (market, name) in enumerate(zip(PRICE_COLUMNS, MARKETS)):
        axes[0, col].set_title(name)
        data = ratings.loc[ratings.market.eq(market)]
        for row, score in enumerate(scores):
            ax = axes[row, col]
            paired = data.pivot(index="seed", columns="method", values=score)[["Raw weights", "EMA weights"]]
            for _, pair in paired.iterrows():
                ax.plot([0, 1], pair, marker="o", alpha=0.6)
            ax.scatter([0, 1], paired.mean(), marker="D", color="#172432", s=60, zorder=3, label="Mean")
            ax.set_xticks([0, 1], ["Raw", "EMA"])
            ax.set_xlim(-0.3, 1.3)
            ax.grid(axis="y", alpha=0.2)
            if col == 0:
                ax.set_ylabel(("Overall MAE", "Spike MAE")[row])
    axes[0, 0].legend(fontsize=8)
    fig.suptitle("October GPU backtest | Paired raw and EMA checkpoints")
    fig.savefig(out / "raw_vs_ema.png", dpi=160)
    plt.close(fig)
    print(means.round(4).to_string())


if __name__ == "__main__":
    main()
