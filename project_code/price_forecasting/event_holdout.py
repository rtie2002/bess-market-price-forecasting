"""Forward event checks for the original and augmented 2-hour margin TCN.

Each fold trains before a historical scarcity event, selects its checkpoint on
the preceding week, then scores the next event day. No event-day label enters
the scaler, fit, or checkpoint selection. Outputs include margin waveforms.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from margin_expert import (HERE, fit_margin_tcn, predict_margin_tcn,
                           read_margins)
from train import PriceWindows, make_dataloaders


FOLDS = (
    ("2026-07-21", "2026-07-28"),
    ("2026-08-28", "2026-09-04"),
)


def subset(reference: PriceWindows, indices: np.ndarray, time: pd.Series) -> PriceWindows:
    return PriceWindows(reference.features.numpy(), reference.targets.numpy(),
                        indices, reference.window, time)


def main() -> None:
    out_root = HERE / "outputs" / "event_holdout"
    out_root.mkdir(parents=True, exist_ok=True)
    margin = read_margins()
    summaries = []
    for validation_day, event_day in FOLDS:
        loaders, scales = make_dataloaders(validation_start=validation_day)
        train = loaders["train"].dataset
        x = train.features.numpy()
        raw = pd.read_csv(HERE / "dataset" / "training_forecasts_wide_with_prices.csv",
                          usecols=["period_sgt"])
        time = pd.to_datetime(raw.period_sgt, utc=True).dt.tz_convert("Asia/Singapore")
        event_start = pd.Timestamp(event_day, tz="Asia/Singapore")
        event_end = event_start + pd.Timedelta(days=1)
        first_event_decision = event_start - pd.Timedelta(hours=2)
        candidates = loaders["valid"].dataset.indices
        valid_indices = candidates[(time.iloc[candidates] + pd.Timedelta(minutes=30)
                                    <= first_event_decision).to_numpy()]
        event_indices = candidates[((time.iloc[candidates] >= event_start)
                                     & (time.iloc[candidates] < event_end)).to_numpy()]
        valid = subset(train, valid_indices, time)
        event = subset(train, event_indices, time)
        for augmented in (False, True):
            run_name = f"{event_day}_{'augmented' if augmented else 'original'}"
            out = out_root / run_name
            out.mkdir(parents=True, exist_ok=True)
            model, center, width, epoch = fit_margin_tcn(
                train, margin, valid, out,
                augment_demand_shifts=augmented,
                x_scale=scales["x_scale"],
                input_columns=scales["input_columns"])
            predicted = predict_margin_tcn(model, x, event.indices, event.window,
                                           center, width)
            actual = margin[event.indices]
            triggered = predicted < 0
            negative = actual < 0
            frame = pd.DataFrame({"period_sgt": event.target_periods.astype(str),
                                  "actual_margin_mw": actual,
                                  "predicted_margin_mw": predicted,
                                  "true_scarcity": negative,
                                  "predicted_scarcity": triggered})
            frame.to_csv(out / "event_predictions.csv", index=False)
            summary = {"event": event_day, "model": "augmented" if augmented else "original",
                       "train_samples": len(train), "valid_samples": len(valid),
                       "selected_epoch": epoch, "event_periods": len(event),
                       "true_negative": int(negative.sum()),
                       "caught": int((negative & triggered).sum()),
                       "false_alarms": int((~negative & triggered).sum()),
                       "margin_mae_mw": float(np.abs(predicted - actual).mean())}
            summaries.append(summary)
            fig, ax = plt.subplots(figsize=(13, 4))
            hours = pd.to_datetime(frame.period_sgt).dt.strftime("%H:%M")
            ax.plot(hours, actual, label="Actual margin", linewidth=2)
            ax.plot(hours, predicted, label="Predicted margin", linewidth=2)
            ax.axhline(0, color="black", linestyle="--", linewidth=1,
                       label="Scarcity threshold: 0 MW")
            ax.set_title(f"Forward-held-out {event_day} | {summary['model']} | "
                         f"caught {summary['caught']}/{summary['true_negative']}, "
                         f"false alarms {summary['false_alarms']}")
            ax.set_ylabel("Capacity margin (MW)")
            ax.set_xlabel("Singapore time")
            ax.set_xticks(range(0, len(hours), 4))
            ax.tick_params(axis="x", rotation=45)
            ax.legend(loc="best")
            fig.tight_layout()
            fig.savefig(out / "event_margin_waveform.png", dpi=150)
            plt.close(fig)
            print(summary, flush=True)
    pd.DataFrame(summaries).to_csv(out_root / "summary.csv", index=False)
    print(f"Saved forward event checks to {out_root}", flush=True)


if __name__ == "__main__":
    main()
