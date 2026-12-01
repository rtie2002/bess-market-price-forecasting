"""Build model inputs exclusively from timestamped forecasts and old offers."""

import numpy as np
import pandas as pd

from data import ASOF, ISSUE, RAW_FEATURES, SOURCE_FILES, TIME, MARKETS, sgt

CALENDAR = ["slot", "is_weekend", "hour_sin", "hour_cos", "dow_sin", "dow_cos"]
CURRENT = RAW_FEATURES + ["forecast_net_demand_mw"] + CALENDAR
PAST = ["net_lag_1", "net_lag_4", "net_lag_48", "net_mean_4", "net_mean_48"]
SCARCITY = ["tightness_mw", "outage_fraction", "outage_on", "net_change_1", "net_change_4"]
BASE = CURRENT + PAST
FULL = BASE + SCARCITY
OFFER_PUB = "offer_publication_sgt"
OFFER_TIME = "offer_period_sgt"


def forecast_features(frame):
    data = frame[[TIME, ISSUE, ASOF, "lead_hours", *RAW_FEATURES]].sort_values(TIME).copy()
    slot = data[TIME].dt.hour * 2 + data[TIME].dt.minute // 30
    dow = data[TIME].dt.day_of_week
    data["slot"] = slot
    data["is_weekend"] = dow >= 5
    for col, values, period in [("hour", slot, 48), ("dow", dow, 7)]:
        data[f"{col}_sin"] = np.sin(2 * np.pi * values / period)
        data[f"{col}_cos"] = np.cos(2 * np.pi * values / period)
    net = data["forecast_load_mw"] - data["forecast_solar_mw"]
    data["forecast_net_demand_mw"] = net
    for lag in (1, 4, 48):
        data[f"net_lag_{lag}"] = net.shift(lag)
        if not data[ISSUE].shift(lag).iloc[lag:].le(data[ASOF].iloc[lag:]).all():
            raise ValueError(f"Forecast lag {lag} is unavailable at prediction time")
    for length in (4, 48):
        data[f"net_mean_{length}"] = net.shift().rolling(length, min_periods=1).mean()
    outage = data["known_outage_mw_at_issue"]
    data["tightness_mw"] = net + outage
    data["outage_fraction"] = outage / net.clip(lower=1)
    data["outage_on"] = outage > 0
    data["net_change_1"] = net - data["net_lag_1"]
    data["net_change_4"] = net - data["net_lag_4"]
    return data.set_index(TIME)


def offer_snapshots(path):
    cols = ["period_sgt", "period", "assumed_publication_time_sgt", "facility_id",
            "product", "band", "offered_mw", "offer_price_sgd_per_mwh_equiv", "available_mw"]
    raw = pd.read_csv(path, usecols=cols)
    raw[OFFER_TIME] = sgt(raw.pop("period_sgt"))
    raw[OFFER_PUB] = sgt(raw.pop("assumed_publication_time_sgt"))
    snapshot = [OFFER_TIME, OFFER_PUB]
    key = [*snapshot, "facility_id", "product", "band"]
    slot = raw[OFFER_TIME].dt.hour * 2 + raw[OFFER_TIME].dt.minute // 30 + 1
    mismatched = raw["period"].ne(slot)
    bad_snapshots = pd.MultiIndex.from_frame(raw.loc[mismatched, snapshot]).unique()
    clean = raw.loc[~pd.MultiIndex.from_frame(raw[snapshot]).isin(bad_snapshots)].drop_duplicates()
    conflicting = pd.MultiIndex.from_frame(clean.loc[clean.duplicated(key, keep=False), snapshot]).unique()
    clean = clean.loc[~pd.MultiIndex.from_frame(clean[snapshot]).isin(conflicting)]
    counts = clean.groupby([*snapshot, "product"]).size().unstack(fill_value=0)
    expected = [160, 32, 32, 32]
    complete = counts.index[counts.reindex(columns=MARKETS, fill_value=0).eq(expected).all(axis=1)
                            & counts.sum(axis=1).eq(sum(expected))]
    clean = clean.loc[pd.MultiIndex.from_frame(clean[snapshot]).isin(complete)]
    if not (clean[OFFER_TIME] + pd.Timedelta(minutes=30) <= clean[OFFER_PUB]).all():
        raise ValueError(f"Offer publication predates delivery in {path.name}")
    clean["weighted_price"] = clean["offered_mw"] * clean["offer_price_sgd_per_mwh_equiv"]
    grouped = clean.groupby([*snapshot, "product"])
    quantities = grouped["offered_mw"].sum()
    price = grouped["weighted_price"].sum() / quantities.where(quantities > 0)
    stats = pd.concat({"offer_mw": quantities, "offer_weighted_price": price}, axis=1).unstack()
    stats.columns = [f"{metric}_{product.lower()}" for metric, product in stats.columns]
    facility = clean.groupby([*snapshot, "facility_id"])["available_mw"].max()
    stats["offer_total_available_mw"] = facility.groupby(level=snapshot).sum()
    return stats.reset_index(), {
        "rows": len(raw), "period_mismatch_rows": int(mismatched.sum()),
        "conflicting_snapshots": len(conflicting), "complete_snapshots": len(stats),
    }


def add_offers(features, root):
    frames, audit = [], {}
    for key in ("offers_1", "offers_2", "offers_test"):
        snapshot, audit[key] = offer_snapshots(root / SOURCE_FILES[key])
        frames.append(snapshot)
    snapshots = pd.concat(frames).sort_values([OFFER_PUB, OFFER_TIME])
    snapshots = snapshots.drop_duplicates(OFFER_PUB, keep="last")
    columns = [c for c in snapshots if c not in (OFFER_TIME, OFFER_PUB)]
    result = pd.merge_asof(features.reset_index(), snapshots, left_on=ASOF, right_on=OFFER_PUB,
                           direction="backward").set_index(TIME)
    seen = result[OFFER_PUB].notna()
    if not result.loc[seen, OFFER_PUB].le(result.loc[seen, ASOF]).all():
        raise ValueError("Future offer publication entered the feature table")
    result["offer_history_available"] = seen
    audit["matched"] = int(seen.sum())
    audit["missing"] = int((~seen).sum())
    return result, columns + ["offer_history_available"], audit
