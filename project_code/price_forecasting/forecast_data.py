"""Time-aligned datasets and normalization for the shared TCN."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset

from dataset_preprocessing import (CALENDAR_COLUMNS, DATASET_DIR, LEADS,
                                   PRICE_COLUMNS, build_wide_training_dataset, lead_tag)


HERE = Path(__file__).resolve().parent
WIDE_CSV = DATASET_DIR / "training_forecasts_wide_with_prices.csv"
NOVEMBER_CSV = HERE.parents[1] / "Phase_1_Competition_Test_Dataset" / "november_pre_dispatch_forecasts.csv"


def target_calendar_ids(periods: pd.Series) -> torch.Tensor:
    """Return [slot of day, day of week] for each target period in Singapore time."""
    time = periods.dt.tz_convert("Asia/Singapore")
    slot = 2 * time.dt.hour + time.dt.minute // 30
    # Use integer lookup indices. Unlike the continuous inputs, these are not scaled.
    return torch.from_numpy(np.column_stack((slot, time.dt.dayofweek)).astype(np.int64))


class PriceWindows(Dataset):
    """Return historical X, target-period X, and four price labels per sample."""

    def __init__(self, features: np.ndarray, targets: np.ndarray,
                 indices: np.ndarray, window: int, periods: pd.Series) -> None:
        self.features = torch.from_numpy(features.astype(np.float32))
        self.targets = torch.from_numpy(targets.astype(np.float32))
        self.indices = indices
        self.window = window
        self.target_periods = periods.iloc[indices].reset_index(drop=True)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        i = int(self.indices[item])
        return self.features[i - self.window:i], self.features[i], self.targets[i]


def make_dataloaders(config_path: Path = HERE / "config.yaml", *,
                     validation_start: str | None = None, test_start: str | None = None,
                     test_end: str | None = None,
                     include_calendar_columns: bool = True) -> tuple[dict, dict]:
    """Read the saved dataset and build chronological train/valid/test loaders.

    The wide CSV has all four forecast vintages. Only vintages issued by the
    configured decision time are selected as model inputs.
    """
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    window = int(config["data"]["history_window_steps"])
    lead_hours = 1.0

    if not WIDE_CSV.is_file():
        DATASET_DIR.mkdir(parents=True, exist_ok=True)
        build_wide_training_dataset().to_csv(WIDE_CSV, index=False)
        print(f"Created {WIDE_CSV}", flush=True)
    periods = pd.read_csv(WIDE_CSV)
    if tuple(periods.columns[-4:]) != PRICE_COLUMNS:
        raise ValueError("The saved CSV must end with the four price labels")
    periods["period_sgt"] = pd.to_datetime(
        periods["period_sgt"], utc=True
    ).dt.tz_convert("Asia/Singapore")
    periods = periods.sort_values("period_sgt").reset_index(drop=True)
    time = periods["period_sgt"]
    if time.duplicated().any() or not time.diff().iloc[1:].eq(pd.Timedelta(minutes=30)).all():
        raise ValueError("Expected unique, continuous half-hour target periods")

    # Shared history and current context use the 3h, 2h, and 1h vintages.
    # The Energy-only 0.5h update is assembled separately in shared_train.py.
    available = [lead for lead in LEADS if lead >= lead_hours]
    current_tag = lead_tag(lead_hours)
    periods["forecast_net_demand_mw"] = (
        periods[f"forecast_load_mw_{current_tag}"]
        - periods[f"forecast_solar_mw_{current_tag}"]
    )
    input_columns = (
        *(f"forecast_load_mw_{lead_tag(lead)}" for lead in available),
        *(f"forecast_solar_mw_{lead_tag(lead)}" for lead in available),
        *(f"known_outage_mw_at_issue_{lead_tag(lead)}" for lead in available),
        "forecast_net_demand_mw",
    )
    if include_calendar_columns:
        input_columns += CALENDAR_COLUMNS

    # The first validation forecast is made before its target period, so
    # exclude training labels whose delivery ends after that decision.
    valid_start = pd.Timestamp(validation_start or config["split"]["validation_start"],
                               tz="Asia/Singapore")
    test_start = pd.Timestamp(test_start or config["split"]["test_start"], tz="Asia/Singapore")
    if valid_start >= test_start:
        raise ValueError("Validation must start before the test period")
    indices = np.arange(window, len(periods))
    first_valid_asof = valid_start - pd.Timedelta(hours=lead_hours)
    first_test_asof = test_start - pd.Timedelta(hours=lead_hours)
    train_idx = indices[(time.iloc[indices] + pd.Timedelta(minutes=30)) <= first_valid_asof]
    # The checkpoint used for the first test decision cannot be selected with
    # validation prices whose delivery period ends after that decision.
    valid_idx = indices[(time.iloc[indices] >= valid_start)
                        & ((time.iloc[indices] + pd.Timedelta(minutes=30)) <= first_test_asof)]
    test_mask = time.iloc[indices] >= test_start
    if test_end is not None:
        test_mask &= time.iloc[indices] < pd.Timestamp(test_end, tz="Asia/Singapore")
    test_idx = indices[test_mask]
    if not (len(train_idx) and len(valid_idx) and len(test_idx)):
        raise ValueError("All chronological splits must contain at least one target")

    x = periods.loc[:, input_columns].to_numpy(dtype=np.float64)
    y = periods.loc[:, PRICE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Missing or non-finite input/price in saved CSV")

    # Normalize each X column and each of the four price columns separately.
    # Fit the constants on training dates only; validation/test dates must not
    # influence them. fit_x also includes the first `window` rows: those rows
    # are input history for training samples, but are never training labels.
    fit_x = x[:train_idx[-1] + 1]
    # For input column j: median_j = median(fit_x[:, j]);
    # IQR_j = Q75(fit_x[:, j]) - Q25(fit_x[:, j]). IQR measures the width
    # of the middle 50% of values and is less affected by rare extremes
    # than the standard deviation used in z-score normalization.
    x_median = np.median(fit_x, axis=0)
    x_scale = np.subtract(*np.percentile(fit_x, [75, 25], axis=0))
    # Sparse outage MW has IQR=0. Use its training standard deviation instead,
    # so 1000 MW does not enter the network as 1000 while load is near 1.
    # Keep binary calendar flags in their original 0/1 range.
    for j, column in enumerate(input_columns):
        if x_scale[j] == 0:
            x_scale[j] = (np.std(fit_x[:, j]) if column != "is_weekend" else 1.0)
    x_scale[x_scale == 0] = 1.0
    # Use only price labels selected for training, and fit a different median
    # and IQR for Energy, Primary, Contingency, and Regulation (axis=0).
    y_median = np.median(y[train_idx], axis=0)
    y_scale = np.subtract(*np.percentile(y[train_idx], [75, 25], axis=0))
    y_scale[y_scale == 0] = 1.0
    # X_scaled_j = (X_j - median_j) / IQR_j. This applies to every row after
    # the constants have been fit; X itself is not passed through asinh.
    x = (x - x_median) / x_scale
    # y_scaled_k = asinh((price_k - median_k) / IQR_k). asinh compresses large
    # positive AND negative deviations while remaining defined at zero.
    # A model predicts y_scaled; recover S$/MWh with the inverse below:
    # price_k = median_k + IQR_k * sinh(predicted_y_scaled_k).
    y = np.arcsinh((y - y_median) / y_scale)

    batch_size = int(config["training"]["batch_size"])
    loaders = {
        "train": DataLoader(PriceWindows(x, y, train_idx, window, time),
                            batch_size=batch_size, shuffle=True),
        "valid": DataLoader(PriceWindows(x, y, valid_idx, window, time),
                            batch_size=batch_size, shuffle=False),
        "test": DataLoader(PriceWindows(x, y, test_idx, window, time),
                           batch_size=batch_size, shuffle=False),
    }
    scales = {
        "input_columns": input_columns,
        "price_columns": PRICE_COLUMNS,
        "forecast_lead_hours": lead_hours,
        "history_window_steps": window,
        "training_last_period": str(time.iloc[train_idx[-1]]),
        "validation_start": str(valid_start),
        "test_start": str(test_start),
        "october_history": periods.loc[time >= pd.Timestamp("2026-10-31", tz="Asia/Singapore"), ["period_sgt", *input_columns]].tail(window).copy(),
        "x_median": x_median,
        "x_scale": x_scale,
        "y_median": y_median,
        "y_scale": y_scale,
        "inverse_prices": lambda z: y_median + y_scale * np.sinh(z),
    }
    return loaders, scales


def make_november_inputs(scales):
    """Use only forecast vintages issued by each November decision time."""
    f = pd.read_csv(NOVEMBER_CSV, usecols=[
        "period_sgt", "issue_time_sgt", "lead_hours", "forecast_load_mw",
        "forecast_solar_mw", "known_outage_mw_at_issue",
    ])
    f["period_sgt"] = pd.to_datetime(f["period_sgt"], utc=True).dt.tz_convert("Asia/Singapore")
    f["issue_time_sgt"] = pd.to_datetime(f["issue_time_sgt"], utc=True).dt.tz_convert("Asia/Singapore")
    if f.duplicated(["period_sgt", "lead_hours"]).any():
        raise ValueError("Duplicate November target/lead pairs")
    if not f["issue_time_sgt"].eq(f["period_sgt"] - pd.to_timedelta(f["lead_hours"], unit="h")).all():
        raise ValueError("A November forecast was issued at the wrong time")
    out = pd.DataFrame({"period_sgt": sorted(f["period_sgt"].unique())})
    for lead in LEADS:
        tag = lead_tag(lead)
        v = f.loc[np.isclose(f["lead_hours"], lead), [
            "period_sgt", "forecast_load_mw", "forecast_solar_mw",
            "known_outage_mw_at_issue",
        ]].copy()
        v = v.rename(columns={name: f"{name}_{tag}" for name in v.columns if name != "period_sgt"})
        out = out.merge(v, on="period_sgt", how="left", validate="one_to_one")
    if out.isna().any().any() or not out["period_sgt"].diff().iloc[1:].eq(pd.Timedelta(minutes=30)).all():
        raise ValueError("Missing or discontinuous November forecasts")
    time = out["period_sgt"]
    hour = time.dt.hour + time.dt.minute / 60
    day = time.dt.dayofweek
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["dow_sin"] = np.sin(2 * np.pi * day / 7)
    out["dow_cos"] = np.cos(2 * np.pi * day / 7)
    out["is_weekend"] = (day >= 5).astype(float)
    tag = lead_tag(scales["forecast_lead_hours"])
    out["forecast_net_demand_mw"] = out[f"forecast_load_mw_{tag}"] - out[f"forecast_solar_mw_{tag}"]
    return out
