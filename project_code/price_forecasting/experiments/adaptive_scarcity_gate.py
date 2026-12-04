"""Fit a scarcity switch on forward AdaLN forecasts and compare it on October."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from dataset_preprocessing import PRICE_CSV
from experiments.calendar_residual import plot_waveforms, read_fold, score_october, sgt
from forecast_data import HERE, WIDE_CSV
from run_forecast import command
from shared_train import fit_scale


ROOT = HERE / "outputs" / "scarcity_gate"
# Each TCN prices a block after its own chronological checkpoint-selection period.
FOLDS = {
    "july_fit": ("2026-07-20", "2026-07-27", "2026-08-03"),
    "september_early": ("2026-08-24", "2026-09-01", "2026-09-16"),
    "september_late": ("2026-09-16", "2026-09-23", "2026-10-01"),
}
CALIBRATION_OFFSETS_MW = (0, 25, 50, 75, 100, 150, 200)
GATE_STRENGTHS = (0.25, 0.50, 0.75, 1.0)
SHIFT_LIMIT_MW = 150.0
TEMPERATURE_MW = 50.0
POSITIVE_WEIGHT = 8.0


class AdaptiveGate(nn.Module):
    """Produce a bounded, period-specific change to the shared 0 MW threshold."""

    def __init__(self, features):
        super().__init__()
        self.linear = nn.Linear(features, 1, bias=False)
        nn.init.zeros_(self.linear.weight)

    def forward(self, features):
        return SHIFT_LIMIT_MW * self.linear(features).squeeze(-1).tanh()


def prepare_folds(device):
    for name, (validation, start, end) in FOLDS.items():
        command("shared_train.py", "--device", device, "--seed", "42", "--backtest-only",
                "--calendar-fusion", "adaln_only", "--validation-start", validation,
                "--test-start", start, "--test-end", end, "--run-name", f"{ROOT.name}/{name}")


def load_gate_features():
    """Use only forecasts available at the target-period 1h decision."""
    columns = ["period_sgt", "forecast_load_mw_1h", "forecast_load_mw_2h",
               "forecast_solar_mw_1h", "forecast_solar_mw_2h",
               "known_outage_mw_at_issue_1h", "known_outage_mw_at_issue_2h"]
    frame = pd.read_csv(WIDE_CSV, usecols=columns)
    index = pd.to_datetime(frame.period_sgt, utc=True).dt.tz_convert("Asia/Singapore")
    net_1h = frame.forecast_load_mw_1h - frame.forecast_solar_mw_1h
    net_2h = frame.forecast_load_mw_2h - frame.forecast_solar_mw_2h
    return pd.DataFrame({
        "net_demand_1h_mw": net_1h.to_numpy(),
        "outage_1h_mw": frame.known_outage_mw_at_issue_1h.to_numpy(),
        "net_demand_revision_mw": (net_1h - net_2h).to_numpy(),
        "outage_revision_mw": (frame.known_outage_mw_at_issue_1h
                               - frame.known_outage_mw_at_issue_2h).to_numpy(),
    }, index=index)


def train_gate(values, predicted_margin, scarce, device):
    """Keep TCN forecasts frozen and fit only the new gate on July labels."""
    center, scale = fit_scale(values)
    inputs = torch.as_tensor((values - center) / scale, dtype=torch.float32, device=device)
    margin = torch.as_tensor(predicted_margin, dtype=torch.float32, device=device)
    labels = torch.as_tensor(scarce, dtype=torch.float32, device=device)
    model = AdaptiveGate(inputs.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    pos_weight = torch.tensor(POSITIVE_WEIGHT, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    history = []
    for step in range(1, 101):
        logits = (model(inputs) - margin) / TEMPERATURE_MW
        # Keep the small gate close to the original rule with limited early events.
        loss = loss_fn(logits, labels) + 0.02 * model.linear.weight.square().sum()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        history.append({"step": step, "training_loss": loss.item()})
    return model, center, scale, history


def shifts_for(fold, features, model, center, scale, device):
    values = features.loc[fold.periods].to_numpy()
    inputs = torch.as_tensor((values - center) / scale, dtype=torch.float32, device=device)
    with torch.inference_mode():
        return model(inputs).cpu().numpy()


def event_scores(predicted, actual_negative):
    return int((predicted & actual_negative).sum()), int((predicted & ~actual_negative).sum())


def calibrate_rule(margins, shifts, actual_negative):
    """Select an operating point on September, then freeze it for October."""
    base_caught, base_false = event_scores(margins < 0, actual_negative)
    rows = []
    for offset in CALIBRATION_OFFSETS_MW:
        caught, false = event_scores(margins < offset, actual_negative)
        rows.append({"rule": "global", "offset_mw": offset, "strength": 0.0,
                     "caught": caught, "false_alarms": false})
    # Compare smaller learned shifts without simultaneously moving the global threshold.
    for strength in GATE_STRENGTHS:
        caught, false = event_scores(margins < strength * shifts, actual_negative)
        rows.append({"rule": "adaptive", "offset_mw": 0, "strength": strength,
                     "caught": caught, "false_alarms": false})
    budget = base_false + 1
    table = pd.DataFrame(rows)
    choices = table.loc[table.false_alarms <= budget]
    # Global 0 MW is always eligible and wins exact ties.
    best = choices.sort_values(["caught", "false_alarms", "rule", "strength", "offset_mw"],
                               ascending=[False, True, False, True, True]).iloc[0]
    if best.caught == base_caught and best.false_alarms == base_false:
        best = table.loc[(table.rule == "global") & (table.offset_mw == 0)].iloc[0]
    return table, best.to_dict(), budget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--prepare-folds", action="store_true", help="Train the three historical AdaLN folds")
    parser.add_argument("--october-run", type=Path, default=HERE / "outputs/calendar_only/adaln_only")
    args = parser.parse_args()
    if args.prepare_folds:
        prepare_folds(args.device)

    actual = pd.read_csv(PRICE_CSV, usecols=["period_sgt", "raw_capacity_margin_mw"])
    actual.period_sgt = pd.to_datetime(actual.period_sgt, utc=True).dt.tz_convert("Asia/Singapore")
    margin_truth = actual.set_index("period_sgt", verify_integrity=True).raw_capacity_margin_mw
    july, sep_early, sep_late = [read_fold(ROOT / name, margin_truth) for name in FOLDS]
    oct_fold = read_fold(args.october_run, margin_truth)
    if not (july.periods.max() < sep_early.periods.min()
            <= sep_early.periods.max() < sep_late.periods.min()
            and oct_fold.periods.min() == sgt("2026-10-01")):
        raise ValueError("Expected July fitting, subsequent September calibration, and an October comparison")
    # Only outcomes that have finished by the 1h decision for October 1 enter calibration.
    sep_late_valid = (sep_late.periods + pd.Timedelta(minutes=30)) <= sgt("2026-09-30 23:00")
    features = load_gate_features()
    gate, center, scale, loss = train_gate(features.loc[july.periods].to_numpy(), july.margin,
                                          july.actual_margin < 0, args.device)
    july_shifts, sep_early_shifts, sep_late_shifts, october_shifts = [
        shifts_for(fold, features, gate, center, scale, args.device)
        for fold in (july, sep_early, sep_late, oct_fold)
    ]
    sep_margin = np.concatenate((sep_early.margin, sep_late.margin[sep_late_valid]))
    sep_shifts = np.concatenate((sep_early_shifts, sep_late_shifts[sep_late_valid]))
    sep_actual = np.concatenate((sep_early.actual_margin, sep_late.actual_margin[sep_late_valid]))
    table, choice, budget = calibrate_rule(sep_margin, sep_shifts, sep_actual < 0)
    out = ROOT / "comparison"
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "september_selection.csv", index=False)
    pd.DataFrame(loss).to_csv(out / "gate_training_loss.csv", index=False)
    torch.save(gate.state_dict(), out / "gate_model.pt")
    metadata = {
        "device": args.device, "trained_periods": len(july.periods),
        "training_positive_periods": int((july.actual_margin < 0).sum()),
        "calibration_periods": len(sep_margin), "calibration_positive_periods": int((sep_actual < 0).sum()),
        "false_alarm_budget": budget, "selected": choice, "max_shift_mw": SHIFT_LIMIT_MW,
        "temperature_mw": TEMPERATURE_MW, "positive_weight": POSITIVE_WEIGHT,
        "features": features.columns.tolist(), "center": center.tolist(), "scale": scale.tolist(),
        "july_shift_range_mw": [float(july_shifts.min()), float(july_shifts.max())],
    }
    (out / "gate_settings.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2), flush=True)

    chosen_limit = choice["offset_mw"] + choice["strength"] * october_shifts
    october = np.ones(len(oct_fold.periods), dtype=bool)
    periods, series = score_october(oct_fold, october, (
        ("TCN", oct_fold.raw, 0),
        ("Threshold", oct_fold.raw, 50),  # Previous October observation, shown only as a reference.
        ("Adaptive half", oct_fold.raw, 0.50 * october_shifts),
        ("Adaptive", oct_fold.raw, october_shifts),
        ("Selected", oct_fold.raw, chosen_limit),
    ), out)
    report = pd.read_csv(out / "october_predictions.csv")
    report["adaptive_threshold_mw"] = october_shifts
    report["adaptive_scarcity_score"] = torch.sigmoid(torch.from_numpy(
        (october_shifts - oct_fold.margin) / TEMPERATURE_MW)).numpy()
    report["selected_threshold_mw"] = chosen_limit
    report.to_csv(out / "october_predictions.csv", index=False)
    report.loc[oct_fold.actual_margin < 0, ["period_sgt", "actual_margin_mw", "predicted_margin_mw",
        "adaptive_threshold_mw", "adaptive_scarcity_score", "TCN_triggered", "Adaptive_triggered",
        "Adaptive half_triggered", "Threshold_triggered", "Selected_triggered"]].to_csv(
            out / "october_scarcity_events.csv", index=False)
    plot_waveforms(periods, series, "2026-10-12 12:00", "2026-10-13 10:00",
                   out / "spike_waveforms.png", "October 12–13 | Fixed vs trained scarcity gate",
                   ("Actual", "TCN", "Adaptive"))
    print(f"Results: {out}", flush=True)


if __name__ == "__main__":
    main()
