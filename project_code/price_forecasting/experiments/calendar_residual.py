"""Calibrate a small calendar correction and a margin threshold on September forecasts."""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn

from dataset_preprocessing import PRICE_COLUMNS, PRICE_CSV
from forecast_data import HERE, target_calendar_ids


MARKETS = ("Energy", "Primary", "Contingency", "Regulation")
THRESHOLDS_MW = (0, 25, 50, 75, 100, 150, 200)
RESIDUAL_STRENGTHS = (0.0, 0.25, 0.5, 1.0)


def sgt(date):
    return pd.Timestamp(date, tz="Asia/Singapore")


@dataclass
class ForecastFold:
    periods: pd.Series
    raw: np.ndarray
    truth: np.ndarray
    margin: np.ndarray
    actual_margin: np.ndarray
    p99: np.ndarray
    price_iqr: np.ndarray
    scarcity_prices: np.ndarray

    def apply_threshold(self, raw, threshold):
        triggered = self.margin < threshold
        return np.where(triggered[:, None], self.scarcity_prices, raw), triggered

    def normal_price_mask(self):
        # This mask uses only model forecasts and training-fold statistics.
        return (self.margin[:, None] >= 0) & (self.raw < self.p99)


def read_fold(folder, margin_truth):
    settings = json.loads((folder / "settings.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(folder / "test_predictions.csv")
    periods = pd.to_datetime(frame.period_sgt, utc=True).dt.tz_convert("Asia/Singapore")
    p99 = (pd.read_csv(folder / "metrics.csv").drop_duplicates("market").set_index("market")
           .loc[list(PRICE_COLUMNS), "train_p99_threshold"].to_numpy())
    fold = ForecastFold(
        periods=periods,
        raw=frame[[f"baseline_{c}" for c in PRICE_COLUMNS]].to_numpy(),
        truth=frame[[f"actual_{c}" for c in PRICE_COLUMNS]].to_numpy(),
        margin=frame.predicted_capacity_margin_mw.to_numpy(),
        actual_margin=margin_truth.loc[periods].to_numpy(),
        p99=p99,
        price_iqr=np.asarray(settings["price_iqr"]),
        scarcity_prices=np.asarray(settings["scarcity_prices"]),
    )
    forecast, _ = fold.apply_threshold(fold.raw, settings.get("scarcity_threshold_mw", 0.0))
    # Verify that the experiment reproduces the original price switch before changing it.
    np.testing.assert_allclose(forecast, frame[[f"predicted_{c}" for c in PRICE_COLUMNS]].to_numpy())
    return fold


class CalendarResidual(nn.Module):
    """Predict four small corrections to fixed TCN price predictions."""

    def __init__(self, encoding):
        super().__init__()
        self.encoding = encoding
        if encoding == "embedding":
            self.slot = nn.Embedding(48, 4)
            self.weekday = nn.Embedding(7, 2)
        self.delta = nn.Linear(6 if encoding == "embedding" else 7, len(MARKETS))
        nn.init.zeros_(self.delta.weight)
        nn.init.zeros_(self.delta.bias)

    def forward(self, calendar_ids):
        if self.encoding == "embedding":
            calendar = torch.cat((self.slot(calendar_ids[:, 0]), self.weekday(calendar_ids[:, 1])), dim=1)
        else:
            # Two daily harmonics share information across neighbouring slots and midnight.
            phase = calendar_ids[:, 0] * (2 * torch.pi / 48)
            weekend = (calendar_ids[:, 1] >= 5).to(phase.dtype)
            sin_day, cos_day = phase.sin(), phase.cos()
            calendar = torch.stack((sin_day, cos_day, (2 * phase).sin(), (2 * phase).cos(),
                                    weekend, weekend * sin_day, weekend * cos_day), dim=1)
        # Bound each correction to half of that market's training IQR.
        return 0.5 * torch.tanh(self.delta(calendar))


def fit_residual(fit_parts, validation, validation_rows, device, seed, encoding):
    """Fit only on earlier out-of-sample TCN residuals, scaled per market."""
    torch.manual_seed(seed)
    model = CalendarResidual(encoding).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    ids = torch.cat([target_calendar_ids(fold.periods[rows]) for fold, rows in fit_parts]).to(device)
    errors = np.concatenate([(fold.truth - fold.raw)[rows] for fold, rows in fit_parts])
    mask = np.concatenate([(fold.normal_price_mask() & (fold.truth < fold.p99))[rows]
                           for fold, rows in fit_parts])
    # Prices are fitted on the same physical scale used by the latest fitted TCN.
    scale = validation.price_iqr
    target = torch.as_tensor(errors / scale, dtype=torch.float32, device=device)
    keep = torch.as_tensor(mask, device=device)
    for _ in range(80):
        optimizer.zero_grad()
        error = nn.functional.huber_loss(model(ids), target, reduction="none")
        # Give each market equal weight regardless of how many ordinary periods it has.
        loss = (error.masked_fill(~keep, 0).sum(dim=0) / keep.sum(dim=0)).mean()
        loss.backward()
        optimizer.step()

    with torch.inference_mode():
        correction = model(target_calendar_ids(validation.periods).to(device)).cpu().numpy()
    delta = correction * scale * validation.normal_price_mask()
    eligible = (validation.truth < validation.p99) & validation_rows[:, None]
    scores = []
    for strength in RESIDUAL_STRENGTHS:
        prices, _ = validation.apply_threshold(validation.raw + strength * delta, 0)
        # Equal-market MAE on ordinary September prices, including any false activations.
        error = np.abs(prices - validation.truth) / scale
        score = (np.where(eligible, error, 0).sum(axis=0) / eligible.sum(axis=0)).mean()
        scores.append({"strength": strength, "normal_mae_iqr": float(score)})
    return model, delta, min(scores, key=lambda row: row["normal_mae_iqr"])["strength"], scores


def select_threshold(parts):
    """Increase recall subject to at most one extra false alarm in September."""
    scores = []
    for threshold in THRESHOLDS_MW:
        caught = false_alarms = 0
        for fold, rows in parts:
            truth = fold.actual_margin[rows] < 0
            triggered = fold.margin[rows] < threshold
            caught += int((truth & triggered).sum())
            false_alarms += int((~truth & triggered).sum())
        scores.append({"threshold_mw": threshold, "caught": caught, "false_alarms": false_alarms})
    budget = scores[0]["false_alarms"] + 1
    best = min((row for row in scores if row["false_alarms"] <= budget),
               key=lambda row: (-row["caught"], row["false_alarms"], row["threshold_mw"]))
    return best["threshold_mw"], scores


def score_october(fold, october, trials, out):
    observed = fold.truth[october]
    scarce = fold.actual_margin[october] < 0
    report = pd.DataFrame({"period_sgt": fold.periods[october], "actual_margin_mw": fold.actual_margin[october],
                           "predicted_margin_mw": fold.margin[october]})
    for k, market in enumerate(MARKETS):
        report[f"Actual_{market}"] = observed[:, k]
    scores = []
    series = {"Actual": observed}
    for name, raw, threshold in trials:
        forecast, triggered = fold.apply_threshold(raw, threshold)
        forecast, triggered = forecast[october], triggered[october]
        series[name] = forecast
        report[f"{name}_triggered"] = triggered
        for k, market in enumerate(MARKETS):
            report[f"{name}_{market}"] = forecast[:, k]
            error = forecast[:, k] - observed[:, k]
            spike = observed[:, k] >= fold.p99[k]
            scores.append({"method": name, "market": market, "mae": np.abs(error).mean(),
                           "normal_mae": np.abs(error[~spike]).mean(),
                           "spike_mae": np.abs(error[spike]).mean(),
                           "rmse": np.sqrt(np.mean(error**2)), "caught": int((triggered & scarce).sum()),
                           "scarce": int(scarce.sum()), "false_alarms": int((triggered & ~scarce).sum())})
    report.to_csv(out / "october_predictions.csv", index=False)
    metrics = pd.DataFrame(scores)
    metrics.to_csv(out / "october_metrics.csv", index=False)
    print(metrics.to_string(index=False), flush=True)
    return report.period_sgt, series


def plot_waveforms(periods, series, start, end, path, title, visible):
    interval = periods.between(sgt(start), sgt(end))
    fig, axes = plt.subplots(4, 1, figsize=(11, 10), sharex=True, layout="constrained")
    styles = {"Actual": "-", "TCN": "--", "Residual": ":", "Threshold": "-.", "Combined": "-"}
    colors = {"Actual": "black", "TCN": "#3668a8", "Residual": "#df8c16",
              "Threshold": "#188573", "Combined": "#912e65"}
    for k, ax in enumerate(axes):
        for name in visible:
            ax.plot(periods[interval], series[name][interval.to_numpy(), k], lw=1.5,
                    label=name, linestyle=styles.get(name, "-"), color=colors.get(name, "#912e65"))
        ax.set_ylabel(f"{MARKETS[k]}\nS$/MWh" + (" eq." if k else ""))
        ax.grid(alpha=0.22)
    axes[0].legend(loc="upper right", ncol=3)
    locator = mdates.AutoDateLocator(tz=periods.dt.tz)
    axes[-1].xaxis.set_major_locator(locator)
    axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator, tz=periods.dt.tz))
    axes[-1].set_xlabel("Singapore time")
    fig.suptitle(title)
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE / "outputs" / "calendar_residual")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--residual-encoding", choices=("embedding", "harmonic"), default="embedding")
    parser.add_argument("--include-july-margin", action="store_true",
                        help="Add the independent July 27 to August 2 fold to threshold calibration")
    args = parser.parse_args()
    margin = pd.read_csv(PRICE_CSV, usecols=["period_sgt", "raw_capacity_margin_mw"])
    margin.period_sgt = pd.to_datetime(margin.period_sgt, utc=True).dt.tz_convert("Asia/Singapore")
    margin_truth = margin.set_index("period_sgt", verify_integrity=True).raw_capacity_margin_mw
    early = read_fold(args.root / "early_base", margin_truth)
    late = read_fold(args.root / "late_base", margin_truth)
    if not (early.periods.max() < late.periods.min() < sgt("2026-09-27")):
        raise ValueError("Expected separate early and late September forward folds")

    # Labels must finish delivery by the first decision time of the next split.
    past_delivery = late.periods + pd.Timedelta(minutes=30)
    september = (past_delivery <= sgt("2026-10-01") - pd.Timedelta(hours=1)).to_numpy()
    fit = (past_delivery <= sgt("2026-09-27") - pd.Timedelta(hours=1)).to_numpy()
    validate = late.periods.ge(sgt("2026-09-27")).to_numpy() & september
    october = late.periods.ge(sgt("2026-10-01")).to_numpy()
    all_early = np.ones(len(early.periods), dtype=bool)
    model, delta, strength, strength_scores = fit_residual(
        ((early, all_early), (late, fit)), late, validate, args.device, args.seed, args.residual_encoding)
    threshold_parts = [(early, all_early), (late, september)]
    if args.include_july_margin:
        july = read_fold(args.root / "july_margin", margin_truth)
        if july.periods.max() >= early.periods.min():
            raise ValueError("The supplemental threshold fold must end before the September fold")
        threshold_parts.insert(0, (july, np.ones(len(july.periods), dtype=bool)))
    threshold_mw, threshold_scores = select_threshold(threshold_parts)

    out = args.root / f"comparison_{args.residual_encoding}{'_july' if args.include_july_margin else ''}"
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "calendar_residual.pt")
    pd.DataFrame(strength_scores).to_csv(out / "september_residual_selection.csv", index=False)
    pd.DataFrame(threshold_scores).to_csv(out / "september_threshold_selection.csv", index=False)
    (out / "selection.json").write_text(json.dumps({
        "seed": args.seed, "device": args.device, "encoding": args.residual_encoding,
        "strength": strength, "threshold_mw": threshold_mw,
        "include_july_margin": args.include_july_margin,
        "fit_rows": int(all_early.sum() + fit.sum()), "residual_validation_rows": int(validate.sum()),
        "threshold_calibration_rows": sum(int(rows.sum()) for _, rows in threshold_parts),
        "threshold_calibration_scarce": sum(int((fold.actual_margin[rows] < 0).sum())
                                            for fold, rows in threshold_parts),
    }, indent=2), encoding="utf-8")
    corrected = late.raw + strength * delta
    periods, series = score_october(late, october, (
        ("TCN", late.raw, 0), ("Residual", corrected, 0),
        ("Threshold", late.raw, threshold_mw), ("Combined", corrected, threshold_mw),
    ), out)
    validation_tcn, _ = late.apply_threshold(late.raw, 0)
    validation_corrected, _ = late.apply_threshold(late.raw + delta, 0)
    plot_waveforms(late.periods[validate],
                   {"Actual": late.truth[validate], "TCN": validation_tcn[validate],
                    "Residual": validation_corrected[validate]},
                   "2026-09-27", "2026-09-30 22:30", out / "september_residual_waveforms.png",
                   "September validation | Full calendar correction before shrinkage",
                   ("Actual", "TCN", "Residual"))
    plot_waveforms(periods, series, "2026-10-01", "2026-10-04 23:30",
                   out / "normal_waveforms.png", "October 1–4 | Calendar correction",
                   ("Actual", "TCN", "Residual"))
    plot_waveforms(periods, series, "2026-10-12 12:00", "2026-10-13 10:00",
                   out / "spike_waveforms.png", f"October 12–13 | Margin cutoff {threshold_mw:+g} MW",
                   ("Actual", "TCN", "Threshold"))
    if strength > 0 and threshold_mw != 0:
        plot_waveforms(periods, series, "2026-10-12 12:00", "2026-10-13 10:00",
                       out / "combined_waveforms.png", "October 12–13 | Residual and margin cutoff",
                       ("Actual", "TCN", "Combined"))
    print(f"Results: {out}", flush=True)


if __name__ == "__main__":
    main()
