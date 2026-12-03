"""Backtest a two-hour-ahead scarcity warning from known forecasts only.

This is a diagnostic first stage, not a calibrated spike probability or a
replacement for the four-price TCN. The October labels are used only for
retrospective evaluation.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dataset_preprocessing import DATASET_DIR


HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
OUT = HERE / "outputs" / "scarcity_detector_2p5m"
TRAIN_CSV = DATASET_DIR / "training_forecasts_wide_with_prices.csv"
NOVEMBER_CSV = ROOT / "Phase_1_Competition_Test_Dataset" / "november_pre_dispatch_forecasts.csv"
RESERVE_COLUMNS = (
    "primary_price_sgd_mwh_equiv",
    "contingency_price_sgd_mwh_equiv",
    "regulation_price_sgd_mwh_equiv",
)
FEATURE_COLUMNS = ("forecast_net_demand_mw", "known_outage_mw_at_issue_2h")
EVENT_PRICE = 100.0  # S$/MWh equivalent; defines a severe reserve-price regime.
NEGATIVE_QUANTILE = 0.98  # About one training false alert per 48-period day.


def add_forecast_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["period_sgt"] = pd.to_datetime(frame["period_sgt"], utc=True).dt.tz_convert("Asia/Singapore")
    frame["forecast_net_demand_mw"] = frame["forecast_load_mw_2h"] - frame["forecast_solar_mw_2h"]
    frame["stress_mw"] = frame["forecast_net_demand_mw"] + frame["known_outage_mw_at_issue_2h"]
    return frame


def summarize(name: str, actual: np.ndarray, score: np.ndarray,
              cutoff: float) -> dict:
    alert = score >= cutoff
    tp = int(np.sum(alert & actual))
    fp = int(np.sum(alert & ~actual))
    fn = int(np.sum(~alert & actual))
    has_both_classes = bool(actual.any() and (~actual).any())
    return {
        "split": name,
        "periods": len(actual),
        "severe_periods": int(actual.sum()),
        "alerts": int(alert.sum()),
        "true_alerts": tp,
        "false_alerts": fp,
        "missed_severe_periods": fn,
        "precision": tp / (tp + fp) if tp + fp else np.nan,
        "recall": tp / (tp + fn) if tp + fn else np.nan,
        "false_alerts_per_day": fp / (len(actual) / 48),
        "average_precision": average_precision_score(actual, score) if actual.any() else np.nan,
        "roc_auc": roc_auc_score(actual, score) if has_both_classes else np.nan,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    data = add_forecast_features(pd.read_csv(TRAIN_CSV))
    # A label is usable only after its 30-minute delivery period. The first
    # 16 September target is decided at 22:00 on 15 September (two-hour lead).
    first_valid = pd.Timestamp("2026-09-16", tz="Asia/Singapore")
    first_test = pd.Timestamp("2026-10-01", tz="Asia/Singapore")
    train_end_asof = first_valid - pd.Timedelta(hours=2)
    valid_end_asof = first_test - pd.Timedelta(hours=2)
    time = data["period_sgt"]
    masks = {
        "train": (time + pd.Timedelta(minutes=30)) <= train_end_asof,
        "valid": (time >= first_valid) & ((time + pd.Timedelta(minutes=30)) <= valid_end_asof),
        "test": time >= first_test,
    }
    event = data.loc[:, RESERVE_COLUMNS].max(axis=1).to_numpy() > EVENT_PRICE

    train = data.loc[masks["train"]]
    train_event = event[masks["train"].to_numpy()]
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=1000, random_state=42,
    ))
    model.fit(train.loc[:, FEATURE_COLUMNS], train_event)

    # Threshold is fixed using training negatives, not October labels. The
    # balanced logistic output is a ranking score, not a calibrated probability.
    train_score = model.decision_function(train.loc[:, FEATURE_COLUMNS])
    model_cutoff = float(np.quantile(train_score[~train_event], NEGATIVE_QUANTILE))
    stress_cutoff = float(np.quantile(train.loc[~train_event, "stress_mw"], NEGATIVE_QUANTILE))
    records = []
    for split, mask in masks.items():
        subset = data.loc[mask].copy()
        actual = event[mask.to_numpy()]
        scores = {
            "logistic": (model.decision_function(subset.loc[:, FEATURE_COLUMNS]), model_cutoff),
            "stress_only": (subset["stress_mw"].to_numpy(), stress_cutoff),
        }
        result = pd.DataFrame({"period_sgt": subset["period_sgt"].astype(str),
                               "severe_reserve_price_observed": actual.astype(int),
                               "stress_mw": subset["stress_mw"].to_numpy()})
        for method, (score, cutoff) in scores.items():
            result[f"{method}_score"] = score
            result[f"{method}_alert"] = (score >= cutoff).astype(int)
            records.append({"method": method, **summarize(split, actual, score, cutoff)})
        result.to_csv(OUT / f"{split}_diagnostic.csv", index=False)

    # After recording the October backtest, refit a separate detector using
    # labels that could be available before the first November decision.
    first_november_asof = pd.Timestamp("2026-11-01", tz="Asia/Singapore") - pd.Timedelta(hours=2)
    final_mask = (time + pd.Timedelta(minutes=30)) <= first_november_asof
    final_train = data.loc[final_mask]
    final_event = event[final_mask.to_numpy()]
    final_model = make_pipeline(StandardScaler(), LogisticRegression(
        C=1.0, class_weight="balanced", max_iter=1000, random_state=42,
    ))
    final_model.fit(final_train.loc[:, FEATURE_COLUMNS], final_event)
    final_train_score = final_model.decision_function(final_train.loc[:, FEATURE_COLUMNS])
    final_model_cutoff = float(np.quantile(final_train_score[~final_event], NEGATIVE_QUANTILE))
    final_stress_cutoff = float(np.quantile(final_train.loc[~final_event, "stress_mw"], NEGATIVE_QUANTILE))

    # November has no price labels; these columns are warnings only.
    future = pd.read_csv(NOVEMBER_CSV)
    future = future.loc[np.isclose(future["lead_hours"], 2), [
        "period_sgt", "issue_time_sgt", "forecast_load_mw", "forecast_solar_mw",
        "known_outage_mw_at_issue",
    ]].rename(columns={
        "forecast_load_mw": "forecast_load_mw_2h",
        "forecast_solar_mw": "forecast_solar_mw_2h",
        "known_outage_mw_at_issue": "known_outage_mw_at_issue_2h",
    })
    future = add_forecast_features(future)
    issue = pd.to_datetime(future["issue_time_sgt"], utc=True).dt.tz_convert("Asia/Singapore")
    if not issue.eq(future["period_sgt"] - pd.Timedelta(hours=2)).all():
        raise ValueError("November 2-hour forecasts are not available at decision time")
    future_score = final_model.decision_function(future.loc[:, FEATURE_COLUMNS])
    warnings = pd.DataFrame({
        "period_sgt": future["period_sgt"].astype(str),
        "stress_mw": future["stress_mw"].to_numpy(),
        "logistic_risk_score_not_probability": future_score,
        "logistic_alert": (future_score >= final_model_cutoff).astype(int),
        "stress_only_alert": (future["stress_mw"].to_numpy() >= final_stress_cutoff).astype(int),
    })
    warnings.to_csv(OUT / "november_warnings.csv", index=False)

    price_file = HERE / "outputs" / "split_2p5m_0p5m" / "november_predictions.csv"
    if price_file.is_file():
        prices = pd.read_csv(price_file)
        prices["period_sgt"] = pd.to_datetime(prices["period_sgt"], utc=True).dt.tz_convert("Asia/Singapore").astype(str)
        combined = prices.merge(warnings, on="period_sgt", validate="one_to_one")
        if len(combined) != len(warnings):
            raise ValueError("Final TCN prices and November warnings have different target periods")
        combined.to_csv(OUT / "november_prices_and_warnings.csv", index=False)

    pd.DataFrame(records).to_csv(OUT / "metrics.csv", index=False)
    joblib.dump(model, OUT / "october_backtest_logistic_detector.joblib")
    joblib.dump(final_model, OUT / "november_final_logistic_detector.joblib")
    (OUT / "settings.json").write_text(json.dumps({
        "event_definition": f"max of three reserve prices > {EVENT_PRICE} S$/MWh equivalent",
        "features": FEATURE_COLUMNS,
        "negative_training_quantile_for_alert": NEGATIVE_QUANTILE,
        "logistic_score_cutoff": model_cutoff,
        "stress_mw_cutoff": stress_cutoff,
        "training_last_label": str(train["period_sgt"].iloc[-1]),
        "november_logistic_score_cutoff": final_model_cutoff,
        "november_stress_mw_cutoff": final_stress_cutoff,
        "november_training_last_label": str(final_train["period_sgt"].iloc[-1]),
        "november_training_severe_periods": int(final_event.sum()),
        "warning": "Balanced logistic score is not a calibrated event probability.",
    }, indent=2), encoding="utf-8")
    print(pd.DataFrame(records).to_string(index=False))
    print(f"Saved diagnostic results to {OUT}")


if __name__ == "__main__":
    main()
