"""Build the saved one-row-per-period training CSV from official source files."""

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
TRAIN_DIR = ROOT / "(Part 1) Phase_1_Competition_Training_Datasets"
DATASET_DIR = HERE / "dataset"
FORECAST_CSV = TRAIN_DIR / "training_pre_dispatch_forecasts.csv"
PRICE_CSV = TRAIN_DIR / "training_market_clearing_prices.csv"

# Output (label)
PRICE_COLUMNS = (
    "energy_price_sgd_mwh",
    "primary_price_sgd_mwh_equiv",
    "contingency_price_sgd_mwh_equiv",
    "regulation_price_sgd_mwh_equiv",
)

LEADS = (3.0, 2.0, 1.0, 0.5)
CALENDAR_COLUMNS = (
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
)


def lead_tag(lead_hours: float) -> str:
    """Turn 0.5 hours into a safe column suffix such as '0p5h'."""
    return f"{lead_hours:g}".replace(".", "p") + "h"


def build_wide_training_dataset() -> pd.DataFrame:
    """Return all four forecast vintages on one row, with price labels last.

    This wide table is useful for inspection. A 2-hour prediction must still
    exclude its 1-hour and 0.5-hour columns when selecting model inputs.
    """
    # Read each official file once. Actual load/solar and post-dispatch fields
    # are deliberately excluded from the input side of this dataset.
    forecast = pd.read_csv(
        FORECAST_CSV,
        usecols=["period_sgt", "issue_time_sgt", "lead_hours",
                 "forecast_load_mw", "forecast_solar_mw",
                 "known_outage_mw_at_issue"],
    )
    prices = pd.read_csv(PRICE_CSV, usecols=["period_sgt", *PRICE_COLUMNS])
    for frame in (forecast, prices):
        frame["period_sgt"] = pd.to_datetime(frame["period_sgt"], utc=True).dt.tz_convert("Asia/Singapore")
    forecast["issue_time_sgt"] = pd.to_datetime(
        forecast["issue_time_sgt"], utc=True
    ).dt.tz_convert("Asia/Singapore")

    if prices["period_sgt"].duplicated().any():
        raise ValueError("Price table has duplicate target periods")
    if forecast.duplicated(["period_sgt", "lead_hours"]).any():
        raise ValueError("Forecast table has duplicate target/lead pairs")

    wide = prices.copy()
    load_columns, solar_columns, outage_columns = [], [], []
    for lead in LEADS:
        tag = lead_tag(lead)
        version = forecast.loc[np.isclose(forecast["lead_hours"], lead), [
            "period_sgt", "issue_time_sgt", "forecast_load_mw",
            "forecast_solar_mw", "known_outage_mw_at_issue",
        ]].copy()
        load_col = f"forecast_load_mw_{tag}"
        solar_col = f"forecast_solar_mw_{tag}"
        outage_col = f"known_outage_mw_at_issue_{tag}"
        # Check the source issue time before dropping this redundant column.
        if not version["issue_time_sgt"].eq(version["period_sgt"] - pd.Timedelta(hours=lead)).all():
            raise ValueError(f"{tag} issue times do not match their lead")
        version = version.drop(columns="issue_time_sgt")
        version.columns = ["period_sgt", load_col, solar_col, outage_col]
        wide = wide.merge(version, on="period_sgt", how="left", validate="one_to_one")
        if wide[[load_col, solar_col, outage_col]].isna().any().any():
            raise ValueError(f"Missing {tag} forecast for at least one target period")
        load_columns.append(load_col)
        solar_columns.append(solar_col)
        outage_columns.append(outage_col)

    wide = wide.sort_values("period_sgt").reset_index(drop=True)
    if not wide["period_sgt"].diff().iloc[1:].eq(pd.Timedelta(minutes=30)).all():
        raise ValueError("Target periods are not continuous half-hours")

    # Calendar fields describe the target period and do not depend on lead.
    time = wide["period_sgt"]
    hour = time.dt.hour + time.dt.minute / 60
    day = time.dt.dayofweek
    wide["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    wide["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    wide["dow_sin"] = np.sin(2 * np.pi * day / 7)
    wide["dow_cos"] = np.cos(2 * np.pi * day / 7)
    wide["is_weekend"] = (day >= 5).astype(float)

    # Keep all four Y columns together at the far right of the saved CSV.
    columns = (["period_sgt"] + load_columns
               + solar_columns + outage_columns + list(CALENDAR_COLUMNS)
               + list(PRICE_COLUMNS))
    return wide.loc[:, columns]


if __name__ == "__main__":
    wide = build_wide_training_dataset()
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    output = DATASET_DIR / "training_forecasts_wide_with_prices.csv"
    wide.to_csv(output, index=False)
    print(f"Saved {len(wide)} target periods to {output}")
