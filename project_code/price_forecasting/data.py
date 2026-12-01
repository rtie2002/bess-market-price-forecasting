"""Read and validate the competition data at a fixed lead time."""

from pathlib import Path

import numpy as np
import pandas as pd

TRAIN = "(Part 1) Phase_1_Competition_Training_Datasets"
PART2 = "(Part 2) Phase_1_Competition_Training_Datasets"
TEST = "Phase_1_Competition_Test_Dataset"
TIME = "target_period_sgt"
ASOF = "asof_sgt"
ISSUE = "issue_time_sgt"
TARGETS = [
    "energy_price_sgd_mwh", "primary_price_sgd_mwh_equiv",
    "contingency_price_sgd_mwh_equiv", "regulation_price_sgd_mwh_equiv",
]
MARKETS = ["Energy", "Primary", "Contingency", "Regulation"]
RAW_FEATURES = ["forecast_load_mw", "forecast_solar_mw", "known_outage_mw_at_issue"]
SOURCE_FILES = {
    "train_x": f"{TRAIN}/training_pre_dispatch_forecasts.csv",
    "train_y": f"{TRAIN}/training_market_clearing_prices.csv",
    "test_x": f"{TEST}/november_pre_dispatch_forecasts.csv",
    "offers_1": f"{TRAIN}/(Part 1) training_offer_stacks_with_delay.csv",
    "offers_2": f"{PART2}/(Part 2)training_offer_stacks_with_delay.csv",
    "offers_test": f"{TEST}/testing_delayed_offer_stacks.csv",
}
DEVELOPMENT = [("august", "2026-08-01", "2026-09-01"), ("september", "2026-09-01", "2026-10-01")]
OCTOBER = ("october_retrospective", "2026-10-01", "2026-11-01")


def sgt(values):
    return pd.to_datetime(values, format="mixed", utc=True).dt.tz_convert("Asia/Singapore")


def validate_grid(times, start, end):
    expected = pd.date_range(start, end, freq="30min", inclusive="left", tz="Asia/Singapore")
    if not pd.DatetimeIndex(times).equals(expected):
        raise ValueError(f"Expected an ordered, unique half-hour grid from {start} to {end}")


def load_forecasts(path: Path, lead, start, end):
    cols = ["period_sgt", "period", ISSUE, "lead_hours", *RAW_FEATURES]
    frame = pd.read_csv(path, usecols=cols)
    frame[TIME] = sgt(frame.pop("period_sgt"))
    frame[ISSUE] = sgt(frame[ISSUE])
    frame = frame.loc[np.isclose(frame["lead_hours"], lead)].sort_values(TIME).reset_index(drop=True)
    frame[ASOF] = frame[TIME] - pd.Timedelta(hours=lead)
    validate_grid(frame[TIME], start, end)
    slot = frame[TIME].dt.hour * 2 + frame[TIME].dt.minute // 30 + 1
    if not frame[ISSUE].eq(frame[ASOF]).all() or not frame["period"].eq(slot).all():
        raise ValueError(f"Issue, lead or period mismatch in {path.name}")
    if not np.isfinite(frame[RAW_FEATURES].to_numpy()).all():
        raise ValueError(f"Non-finite forecast input in {path.name}")
    return frame.drop(columns="period")


def load_data(root: Path, lead):
    historical = load_forecasts(root / SOURCE_FILES["train_x"], lead, "2026-07-01", "2026-11-01")
    future = load_forecasts(root / SOURCE_FILES["test_x"], lead, "2026-11-01", "2026-12-01")
    labels = pd.read_csv(root / SOURCE_FILES["train_y"], usecols=["period_sgt", *TARGETS])
    labels[TIME] = sgt(labels.pop("period_sgt"))
    labels = labels.sort_values(TIME).set_index(TIME)
    validate_grid(labels.index, "2026-07-01", "2026-11-01")
    if not np.isfinite(labels.to_numpy()).all():
        raise ValueError("Market prices contain non-finite labels")
    return pd.concat([historical, future], ignore_index=True), labels


def training_labels(labels, first_asof, delay_minutes):
    # The source has no price publication timestamp. Simulate the configured
    # post-period delay and exclude even prior-month labels if not yet available.
    eligible = labels.index + pd.Timedelta(minutes=30 + delay_minutes) <= first_asof
    return labels.loc[eligible]
