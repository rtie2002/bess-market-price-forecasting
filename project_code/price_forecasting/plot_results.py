"""Render saved TCN training and October backtest results in a fresh process."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


OUT = Path(__file__).resolve().parent / "outputs" / "tcn_first_run"
NAMES = ("energy", "primary", "contingency", "regulation")


def main() -> None:
    metrics = pd.read_csv(OUT / "metrics.csv").query("split == 'test'")
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.axis("off")
    rows = [[market.title(), f"{row.mae_sgd_mwh:.2f}",
             f"{row.rmse_sgd_mwh:.2f}", f"{row.spike_mae_sgd_mwh:.2f}"]
            for market, row in zip(NAMES, metrics.itertuples())]
    table = ax.table(cellText=rows, colLabels=["Market", "MAE", "RMSE", "Spike MAE"],
                     loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.7)
    ax.set_title("October backtest | S$/MWh (spikes: above July–August P99)", pad=18)
    fig.tight_layout()
    fig.savefig(OUT / "october_metrics_table.png", dpi=170)
    plt.close(fig)

    loss = pd.read_csv(OUT / "loss_history.csv")
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(loss.epoch, loss.train_huber, label="Training")
    ax.plot(loss.epoch, loss.valid_huber, label="September validation")
    ax.set(xlabel="Epoch", ylabel="Huber loss (transformed prices)", title="TCN learning curve")
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "loss_history.png", dpi=170)
    plt.close(fig)

    frame = pd.read_csv(OUT / "test_predictions.csv")
    time = pd.to_datetime(frame.period_sgt)
    for subset, name in ((frame, "october_price_overlay"),
                         (frame.loc[time.dt.day.eq(12)], "october_12_price_overlay")):
        dates = pd.to_datetime(subset.period_sgt)
        fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
        for ax, market in zip(axes, NAMES):
            actual_col = next(c for c in subset if c.startswith("actual_") and c.split("_")[1] == market)
            predicted_col = actual_col.replace("actual_", "predicted_", 1)
            ax.plot(dates, subset[actual_col], lw=1, label="Actual")
            ax.plot(dates, subset[predicted_col], lw=1, label="TCN")
            ax.set_ylabel(f"{market.title()}\nS$/MWh")
            ax.grid(alpha=0.2)
            ax.legend(loc="upper right")
        axes[-1].set_xlabel("Singapore time")
        fig.tight_layout()
        fig.savefig(OUT / f"{name}.png", dpi=170)
        plt.close(fig)


if __name__ == "__main__":
    main()
