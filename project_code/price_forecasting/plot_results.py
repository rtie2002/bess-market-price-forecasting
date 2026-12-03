"""Render saved TCN training and October backtest results in a fresh process."""

from datetime import timedelta
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd

from dataset_preprocessing import PRICE_COLUMNS


OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "outputs" / "tcn_first_run"
NAMES = ("energy", "primary", "contingency", "regulation")
COMBINED = "combined" in sys.argv[2:]
SHARED_RAW = "shared-raw" in sys.argv[2:]
SHARED = "shared" in sys.argv[2:] or SHARED_RAW
BASE_LABEL = ("Shared TCN base price" if SHARED_RAW else "Three-model baseline") if SHARED else (
    "1h two-stage" if COMBINED else "TCN")
EXPERT_LABEL = "Shared TCN" if SHARED else ("Combined" if COMBINED else "Margin expert")
if "ema" in sys.argv[2:]:
    BASE_LABEL, EXPERT_LABEL = "Raw weights", "EMA weights"


def plot_waveform(frame: pd.DataFrame, path: Path, title: str, scale: str) -> None:
    """Compare the four observed and predicted prices for one time span."""
    fig, axes = plt.subplots(4, 1, figsize=(15, 9), sharex=True, layout="constrained")
    for ax, market, price_column in zip(axes, NAMES, PRICE_COLUMNS):
        ax.plot(frame["period_sgt"], frame[f"actual_{price_column}"],
                lw=1.2, label="Actual")
        baseline_column = f"baseline_{price_column}"
        if baseline_column in frame:
            ax.plot(frame["period_sgt"], frame[baseline_column],
                    lw=1.0, ls="--", color="tab:gray", label=BASE_LABEL)
        ax.plot(frame["period_sgt"], frame[f"predicted_{price_column}"],
                lw=1.2, label=EXPERT_LABEL if baseline_column in frame else "Predicted")
        ax.set_ylabel(f"{market.title()}\nS$/MWh")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right", ncol=2)

    timezone = frame["period_sgt"].dt.tz
    if scale == "daily":
        start = frame["period_sgt"].iloc[0].normalize()
        axes[-1].set_xlim(start, start + pd.Timedelta(days=1))
        axes[-1].xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3), tz=timezone))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M", tz=timezone))
    elif scale == "weekly":
        axes[-1].xaxis.set_major_locator(mdates.DayLocator(tz=timezone))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b", tz=timezone))
    else:
        axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=mdates.MO, tz=timezone))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b", tz=timezone))
    axes[-1].set_xlabel("Singapore time")
    fig.suptitle(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_all_waveforms(frame: pd.DataFrame, title: str) -> Path:
    """Save overall, every Monday–Sunday week, and every day for either run."""
    waveforms = OUT / "waveforms"
    (waveforms / "weekly").mkdir(parents=True, exist_ok=True)
    (waveforms / "daily").mkdir(parents=True, exist_ok=True)
    plot_waveform(frame, waveforms / "overall.png", f"{title} | all half-hour periods", "overall")

    # The first and last Monday–Sunday weeks may contain only October dates.
    week_start = (frame["period_sgt"] - pd.to_timedelta(frame["period_sgt"].dt.dayofweek, unit="D")).dt.date
    for monday, subset in frame.groupby(week_start, sort=True):
        sunday = monday + timedelta(days=6)
        span = f"{monday}_to_{sunday}"
        plot_waveform(subset, waveforms / "weekly" / f"{span}.png",
                      f"{title} | week {monday} to {sunday}", "weekly")

    for day, subset in frame.groupby(frame["period_sgt"].dt.date, sort=True):
        plot_waveform(subset, waveforms / "daily" / f"{day}.png",
                      f"{title} | {day}", "daily")
    return waveforms


def main() -> None:
    metrics = pd.read_csv(OUT / "metrics.csv").query("split == 'test'")
    fig, ax = plt.subplots(figsize=(9, 1.8))
    ax.axis("off")
    rows = [[market.title(), f"{row.mae_sgd_mwh:.2f}",
             f"{row.rmse_sgd_mwh:.2f}", f"{row.spike_mae_sgd_mwh:.2f}"]
            for market, row in zip(NAMES, metrics.itertuples())]
    table = ax.table(cellText=rows, colLabels=["Market", "MAE", "RMSE", "Spike MAE"],
                     bbox=[0, 0, 1, 0.82], cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(11)
    ax.set_title("October backtest | S$/MWh | spikes above training P99", pad=3)
    fig.savefig(OUT / "october_metrics_table.png", dpi=170, bbox_inches="tight", pad_inches=0.06)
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
    frame["period_sgt"] = pd.to_datetime(frame["period_sgt"], utc=True).dt.tz_convert("Asia/Singapore")
    plot_all_waveforms(frame, "October backtest")

    # These two figures were saved at the output root by older runs.
    for old_name in ("october_price_overlay.png", "october_12_price_overlay.png"):
        (OUT / old_name).unlink(missing_ok=True)


def plot_margin_expert() -> None:
    metrics = pd.read_csv(OUT / "metrics.csv").query("split == 'test'")
    frame = pd.read_csv(OUT / "test_predictions.csv")
    frame["period_sgt"] = pd.to_datetime(frame["period_sgt"], utc=True).dt.tz_convert("Asia/Singapore")
    rows = []
    for label, market in zip(NAMES, PRICE_COLUMNS):
        threshold = metrics.loc[metrics["market"] == market, "train_p99_threshold"].iloc[0]
        actual = frame[f"actual_{market}"]
        spike = actual >= threshold
        for method, column in ((BASE_LABEL, f"baseline_{market}"),
                               (EXPERT_LABEL, f"predicted_{market}")):
            error = frame[column] - actual
            rows.append([label.title(), method, f"{error.abs().mean():.2f}",
                         f"{(error.pow(2).mean())**0.5:.2f}",
                         f"{error[spike].abs().mean():.2f}"])
    fig, ax = plt.subplots(figsize=(10, 3.3))
    ax.axis("off")
    table = ax.table(cellText=rows,
                     colLabels=["Market", "Method", "MAE", "RMSE", "Spike MAE"],
                     colWidths=[0.19, 0.25, 0.17, 0.17, 0.22],
                     bbox=[0, 0, 1, 0.87], cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    ax.set_title("October backtest | S$/MWh | spikes above training P99", pad=3)
    fig.savefig(OUT / "october_metrics_comparison.png", dpi=170,
                bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)

    loss_path = OUT / ("loss_history.csv" if SHARED else "margin_tcn_loss.csv")
    if loss_path.exists():
        loss = pd.read_csv(loss_path)
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(loss.epoch, loss.train_huber, label="Training")
        ax.plot(loss.epoch, loss.valid_huber, label="September validation")
        ax.set(xlabel="Epoch", ylabel="Joint Huber loss" if SHARED else "Huber loss (scaled capacity margin)",
               title="Shared TCN learning curve" if SHARED else "Capacity-margin TCN learning curve")
        ax.grid(alpha=0.2)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / ("loss_history.png" if SHARED else "margin_tcn_loss.png"), dpi=170)
        plt.close(fig)

    waveforms = plot_all_waveforms(frame, f"October backtest | {BASE_LABEL} versus {EXPERT_LABEL}")
    event_day = frame.loc[frame["period_sgt"].dt.date == pd.Timestamp("2026-10-12").date()]
    plot_waveform(event_day, waveforms / "2026-10-12.png", "October 12 | price spike", "daily")
    event_week = frame.loc[(frame["period_sgt"] >= pd.Timestamp("2026-10-12", tz="Asia/Singapore"))
                           & (frame["period_sgt"] < pd.Timestamp("2026-10-19", tz="Asia/Singapore"))]
    plot_waveform(event_week, waveforms / "2026-10-12_to_2026-10-18.png",
                  f"October 12–18 | {BASE_LABEL} versus {EXPERT_LABEL}", "weekly")


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "margin_expert":
        plot_margin_expert()
    else:
        main()
