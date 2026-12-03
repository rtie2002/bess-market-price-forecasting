"""Run the shared TCN on forward holdouts of historical scarcity events."""

import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from dataset_preprocessing import PRICE_CSV
from run_forecast import HERE, command


FOLDS = {
    "2026-07-28": "2026-07-21",
    "2026-09-04": "2026-08-28",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event", choices=FOLDS, action="append", help="Run only selected event dates")
    parser.add_argument("--ema-decay", type=float, help="Also evaluate EMA weights from the same training run")
    args = parser.parse_args()
    root = HERE / "outputs" / "shared_event_holdout"
    root.mkdir(parents=True, exist_ok=True)
    truth = pd.read_csv(PRICE_CSV, usecols=["period_sgt", "raw_capacity_margin_mw"])
    truth.period_sgt = pd.to_datetime(truth.period_sgt, utc=True).dt.tz_convert("Asia/Singapore")
    truth = truth.set_index("period_sgt", verify_integrity=True)
    rows = []
    for event in args.event or FOLDS:
        end = (pd.Timestamp(event) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        name = f"shared_event_holdout/{event}"
        options = ["--ema-decay", str(args.ema_decay)] if args.ema_decay is not None else []
        command("shared_train.py", "--device", "cuda", "--backtest-only", "--run-name", name,
                "--validation-start", FOLDS[event], "--test-start", event, "--test-end", end, *options)
        folder = root / event
        settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
        row = {"event": event, "checkpoint": "Raw weights", "caught": settings["caught"],
               "true_scarce_periods": settings["true_scarce_periods"],
               "false_alarms": settings["false_alarms"],
               "scarcity_prices_available": settings["scarcity_prices_available"]}
        rows.append(row)
        series = [("Raw weights", folder / "test_predictions.csv")]
        if args.ema_decay is not None:
            report = folder / "ema_comparison"
            ema = pd.read_csv(report / "metrics.csv").query("method == 'EMA weights'").iloc[0]
            rows.append(dict(row, checkpoint="EMA weights", caught=ema.caught,
                             false_alarms=ema.false_alarms))
            series.append(("EMA weights", report / "test_predictions.csv"))
        fig, ax = plt.subplots(figsize=(11, 4), layout="constrained")
        for label, path in series:
            frame = pd.read_csv(path)
            time = pd.to_datetime(frame.period_sgt, utc=True).dt.tz_convert("Asia/Singapore")
            if label == "Raw weights":
                ax.plot(time, truth.loc[time, "raw_capacity_margin_mw"], label="Actual")
            ax.plot(time, frame.predicted_capacity_margin_mw, label=label)
        ax.axhline(0, color="gray", ls="--", lw=1)
        ax.set(title=f"Shared TCN | Forward holdout {event}", xlabel="Singapore time", ylabel="Margin (MW)")
        ax.legend()
        ax.grid(alpha=0.2)
        fig.autofmt_xdate()
        fig.savefig(folder / "event_margin_waveform.png", dpi=160)
        plt.close(fig)
        pd.DataFrame(rows).to_csv(root / "summary.csv", index=False)


if __name__ == "__main__":
    main()
