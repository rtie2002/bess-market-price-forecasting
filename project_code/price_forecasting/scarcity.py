"""Capacity-margin target and the shared forecast scarcity rule."""

import numpy as np
import pandas as pd

from dataset_preprocessing import PRICE_CSV
from forecast_data import WIDE_CSV


def read_margins() -> np.ndarray:
    """Align the auxiliary training target to the saved wide CSV by period."""
    wide_time = pd.to_datetime(pd.read_csv(WIDE_CSV, usecols=["period_sgt"])["period_sgt"], utc=True)
    source = pd.read_csv(PRICE_CSV, usecols=["period_sgt", "raw_capacity_margin_mw"])
    source["period_sgt"] = pd.to_datetime(source["period_sgt"], utc=True)
    source = source.sort_values("period_sgt").reset_index(drop=True)
    if not source["period_sgt"].eq(wide_time.reset_index(drop=True)).all():
        raise ValueError("Capacity margin and wide forecasts are not aligned")
    return source["raw_capacity_margin_mw"].to_numpy(dtype=float)


def adjust_prices(base: np.ndarray, predicted_margin: np.ndarray,
                  severe_prices: np.ndarray | None, *,
                  threshold_mw: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Use training-event price medians below the forecast-margin threshold in MW."""
    adjusted = base.copy()
    triggered = predicted_margin < threshold_mw
    if severe_prices is not None:
        adjusted[triggered] = severe_prices
    return adjusted, triggered
