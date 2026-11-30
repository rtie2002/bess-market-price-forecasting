"""Spike-aware, leakage-safe extensions to the baseline price models.

This stage is separate from run_baselines.py so its additional modelling choices
remain attributable. It compares a log-price HGB model with a two-stage model:
the first stage estimates scarcity/high-price probability and the second stage
blends normal and high-price regressors. Selection uses August/September only.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score

from run_baselines import (
    FEATURES,
    TARGETS,
    TARGET_LABELS,
    compute_metrics,
    load_november,
    load_samples,
    plot_error_by_calendar,
    plot_overlay,
    repo_root,
    seasonal_median,
    split_month,
)


SPIKE_FEATURES = FEATURES + [
    "tightness_mw",
    "outage_fraction",
    "outage_nonzero",
    "net_demand_delta_1",
    "net_demand_delta_4",
]


def add_spike_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["tightness_mw"] = frame["forecast_net_demand_mw"] + frame["known_outage_mw_at_issue"]
    frame["outage_fraction"] = frame["known_outage_mw_at_issue"] / frame["forecast_net_demand_mw"].clip(lower=1.0)
    frame["outage_nonzero"] = (frame["known_outage_mw_at_issue"] > 0).astype(int)
    frame["net_demand_delta_1"] = frame["forecast_net_demand_mw"] - frame["net_demand_lag_1"]
    frame["net_demand_delta_4"] = frame["forecast_net_demand_mw"] - frame["net_demand_lag_4"]
    return frame


def regressor(min_leaf: int = 20) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=min_leaf,
        l2_regularization=1.0,
        max_iter=300,
        early_stopping=False,
        random_state=20261201,
    )


def classifier(min_leaf: int = 20) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=min_leaf,
        l2_regularization=1.0,
        max_iter=250,
        early_stopping=False,
        random_state=20261201,
    )


def fit_predict(name: str, train: pd.DataFrame, test: pd.DataFrame):
    imputer = SimpleImputer(strategy="median")
    x_train = imputer.fit_transform(train[SPIKE_FEATURES])
    x_test = imputer.transform(test[SPIKE_FEATURES])
    prediction = np.empty((len(test), len(TARGETS)))
    artefact = {"name": name, "features": SPIKE_FEATURES, "imputer": imputer, "targets": {}}
    diagnostics = []

    for position, target in enumerate(TARGETS):
        y = train[target].to_numpy(dtype=float)
        if name == "log_hgb_tight":
            model = regressor().fit(x_train, np.log1p(y))
            prediction[:, position] = np.expm1(model.predict(x_test))
            artefact["targets"][target] = {"model": model, "kind": "log_hgb"}
            continue

        # p95 is fitted only in the training fold. The positive class receives
        # extra weight because it is about 5% of rows, not because test labels
        # were inspected.
        threshold = float(np.quantile(y, 0.95))
        event = y >= threshold
        normal_model = regressor().fit(x_train, y)
        high_model = regressor(min_leaf=10).fit(x_train, y, sample_weight=np.where(event, 10.0, 1.0))
        event_model = classifier().fit(x_train, event, sample_weight=np.where(event, 10.0, 1.0))
        probability = event_model.predict_proba(x_test)[:, 1]
        blend = np.clip(1.5 * probability, 0.0, 1.0)
        prediction[:, position] = (1.0 - blend) * normal_model.predict(x_test) + blend * high_model.predict(x_test)
        artefact["targets"][target] = {
            "normal_model": normal_model,
            "high_model": high_model,
            "event_model": event_model,
            "threshold": threshold,
        }
        if target in test:
            observed_event = test[target].to_numpy() >= threshold
            diagnostics.append(
                {
                    "market": TARGET_LABELS[position],
                    "train_p95": threshold,
                    "n_events": int(observed_event.sum()),
                    "roc_auc": float(roc_auc_score(observed_event, probability)) if observed_event.any() and (~observed_event).any() else np.nan,
                    "average_precision": float(average_precision_score(observed_event, probability)) if observed_event.any() else np.nan,
                }
            )
    return prediction, artefact, diagnostics


def evaluate_fold(name: str, train: pd.DataFrame, test: pd.DataFrame):
    prediction, artefact, diagnostics = fit_predict(name, train, test)
    naive = seasonal_median(train, test)
    metrics = compute_metrics(test[TARGETS].to_numpy(), prediction, naive, train)
    metrics["model"] = name
    return metrics, prediction, artefact, diagnostics


def select(development_metrics: pd.DataFrame) -> str:
    score = development_metrics.assign(relative_mae=development_metrics["mae"] / development_metrics["naive_mae"])
    return str(score.groupby("model")["relative_mae"].mean().sort_values().index[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=repo_root())
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs" / "spike_v1")
    parser.add_argument("--lead-hours", type=float, default=2.0)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    full = add_spike_features(load_samples(args.data_root, args.lead_hours))
    folds = {
        "dev_a_jul_to_aug": (split_month(full, "2026-07-01", "2026-08-01"), split_month(full, "2026-08-01", "2026-09-01")),
        "dev_b_jul_aug_to_sep": (split_month(full, "2026-07-01", "2026-09-01"), split_month(full, "2026-09-01", "2026-10-01")),
        "heldout_jul_sep_to_oct": (split_month(full, "2026-07-01", "2026-10-01"), split_month(full, "2026-10-01", "2026-11-01")),
    }
    names = ["log_hgb_tight", "two_stage_tight"]
    metrics_all, diagnostic_all, heldout_predictions = [], [], {}
    for fold, (train, test) in folds.items():
        for name in names:
            metrics, prediction, _, diagnostics = evaluate_fold(name, train, test)
            metrics["fold"] = fold
            metrics_all.append(metrics)
            for item in diagnostics:
                item.update({"fold": fold, "model": name})
                diagnostic_all.append(item)
            if fold == "heldout_jul_sep_to_oct":
                heldout_predictions[name] = prediction
    metrics = pd.concat(metrics_all, ignore_index=True)
    metrics.to_csv(output / "metrics_by_market.csv", index=False)
    pd.DataFrame(diagnostic_all).to_csv(output / "spike_classifier_diagnostics.csv", index=False)
    chosen = select(metrics.loc[metrics["fold"].str.startswith("dev_")])

    train_oct, test_oct = folds["heldout_jul_sep_to_oct"]
    selected_prediction = heldout_predictions[chosen]
    prediction_frame = test_oct[["target_period_sgt", "asof_sgt", *TARGETS]].copy()
    for index, target in enumerate(TARGETS):
        prediction_frame[f"{target}_pred"] = selected_prediction[:, index]
    prediction_frame.to_csv(output / "october_predictions.csv", index=False)
    plot_overlay(test_oct, selected_prediction, output / "price_overlay_october.png", f"October held-out spike stage: {chosen}")
    day_mask = test_oct["target_period_sgt"].dt.date == pd.Timestamp("2026-10-12").date()
    plot_overlay(test_oct.loc[day_mask], selected_prediction[day_mask], output / "price_overlay_spike_day.png", f"Spike day 2026-10-12: {chosen}")
    plot_error_by_calendar(test_oct, selected_prediction, output / "error_by_hour_weekday.png")

    # Refit only the model selected without October labels and produce test forecasts.
    november = add_spike_features(load_november(args.data_root, args.lead_hours))
    november_prediction, final_artifact, _ = fit_predict(chosen, full, november)
    handoff = november[["target_period_sgt", "asof_sgt", "lead_hours"]].copy()
    for index, column in enumerate([
        "energy_price_pred_sgd_mwh", "primary_price_pred_sgd_mwh_equiv",
        "contingency_price_pred_sgd_mwh_equiv", "regulation_price_pred_sgd_mwh_equiv",
    ]):
        handoff[column] = november_prediction[:, index]
    handoff["model_version"] = f"spike_v1_{chosen}"
    handoff.to_csv(output / "november_predictions.csv", index=False)
    joblib.dump(final_artifact, output / "final_model.joblib")
    (output / "RUN_LOG.md").write_text(
        f"# Spike-aware experiment\n\n- Generated UTC: {datetime.now(timezone.utc).isoformat()}\n"
        f"- Development-selected model: `{chosen}`\n"
        "- Selection used August and September only. October is reported but was not used for selection.\n"
        "- Two-stage model: p95 event classifier + raw-price normal/high regressors; all thresholds fit in training folds.\n",
        encoding="utf-8",
    )
    (output / "run_manifest.json").write_text(json.dumps({"features": SPIKE_FEATURES, "models": names, "selected": chosen}, indent=2), encoding="utf-8")
    print(f"Completed spike_v1. Development-selected model: {chosen}")


if __name__ == "__main__":
    main()
