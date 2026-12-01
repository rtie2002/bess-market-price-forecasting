"""Run the four-market study and export a reusable model and predictions."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import sys
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from data import ASOF, DEVELOPMENT, ISSUE, OCTOBER, SOURCE_FILES, TARGETS, TIME, load_data, training_labels
from evaluate import ALERT_THRESHOLD, learning_plot, plot_metric_table, plot_overlay, score
from features import BASE, CURRENT, FULL, OFFER_PUB, add_offers, forecast_features
from models import PointModel, SeasonalMedian, SpikeRisk
from run_baselines import git_revision

ROOT = Path(__file__).resolve().parents[2]
SEED = 20261201
PRED = [name.replace("_price_", "_price_pred_") for name in TARGETS]
LOG = logging.getLogger(__name__)


def build_features(forecasts, root, use_offers):
    frame = forecast_features(forecasts)
    pd.testing.assert_frame_equal(forecast_features(forecasts.iloc[::-1]), frame)
    cutoff = pd.Timestamp("2026-09-01", tz="Asia/Singapore")
    prefix = forecasts.loc[forecasts[ASOF] < cutoff]
    pd.testing.assert_frame_equal(forecast_features(prefix), frame.loc[frame[ASOF] < cutoff])
    offer_columns, offer_audit = [], {}
    if use_offers:
        frame, offer_columns, offer_audit = add_offers(frame, root)
    return frame, offer_columns, offer_audit


def candidates(offer_columns):
    config = {
        "seasonal": ("seasonal", ["slot", "is_weekend"]),
        "ridge_current": ("ridge", CURRENT),
        "ridge_lags": ("ridge", BASE),
        "ridge_scarcity": ("ridge", FULL),
        "hgb_scarcity": ("hgb", FULL),
        "p99_mixture": ("hgb", FULL),
        "mlp_shared": ("mlp_shared", FULL),
        "mlp_independent": ("mlp_independent", FULL),
    }
    if offer_columns:
        config["hgb_offers"] = ("hgb", FULL + offer_columns)
    return config


def fit(name, config, x, y, validation=None):
    kind, columns = config[name]
    model = SeasonalMedian() if kind == "seasonal" else PointModel(kind, SEED)
    v = (validation[0][columns], validation[1]) if validation is not None else None
    if kind == "seasonal":
        model.fit(x[columns], y)
    else:
        model.fit(x[columns], y, v)
    return {"name": name, "model": model, "columns": columns}


def predict(bundle, x):
    point = bundle["model"].predict(x[bundle["columns"]])
    risk = bundle["risk"].predict(x[FULL])
    if bundle["name"] == "p99_mixture":
        point = (1 - risk) * point + risk * bundle["risk"].high_price
    if not np.isfinite(point).all() or not np.isfinite(risk).all():
        raise ValueError("Non-finite predictions")
    return point, risk


def prediction_frame(x, point, risk):
    result = x[[ASOF, ISSUE, "lead_hours"]].copy()
    if OFFER_PUB in x:
        result[OFFER_PUB] = x[OFFER_PUB]
    result[PRED] = point
    for i, name in enumerate(TARGETS):
        result[f"risk_above_p99_{name.split('_')[0]}"] = risk[:, i]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lead-hours", type=float, choices=[.5, 1, 2, 3], default=2)
    parser.add_argument("--label-delay-minutes", type=int, default=0, choices=range(0, 1441), metavar="0..1440")
    parser.add_argument("--without-offers", action="store_true")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.StreamHandler(), logging.FileHandler(out / "training.log", encoding="utf-8")])
    started = time.perf_counter()
    forecasts, labels = load_data(args.data_root, args.lead_hours)
    LOG.info("Loaded %d forecast rows and %d price labels", len(forecasts), len(labels))
    features, offer_columns, offer_audit = build_features(forecasts, args.data_root, not args.without_offers)
    config = candidates(offer_columns)
    audit = {"forecast_rows": len(features), "label_rows": len(labels),
             "forecast_issue_equals_asof": bool(features[ISSUE].eq(features[ASOF]).all()),
             "sort_and_future_prefix_checks": "passed", "offers": offer_audit, "folds": {}}
    rows, curves, predictions = [], [], []

    # Selection occurs before fitting or scoring any October candidate.
    def run_fold(name, start, end, development):
        valid_y = labels.loc[(labels.index >= start) & (labels.index < end)]
        valid_x = features.loc[valid_y.index]
        first_asof = valid_x[ASOF].min()
        train_y = training_labels(labels, first_asof, args.label_delay_minutes)
        train_x = features.loc[train_y.index]
        audit["folds"][name] = {
            "train_n": len(train_y), "valid_n": len(valid_y),
            "train_last_target": str(train_y.index.max()), "first_asof": str(first_asof),
            "assumed_latest_label_availability": str(train_y.index.max() + pd.Timedelta(minutes=30 + args.label_delay_minutes)),
        }
        risk_model = SpikeRisk().fit(train_x[FULL], train_y)
        seasonal = fit("seasonal", config, train_x, train_y)["model"].predict(valid_x)
        for candidate in config:
            LOG.info("%s fitting %s (%d -> %d)", name, candidate, len(train_x), len(valid_x))
            bundle = fit(candidate, config, train_x, train_y, (valid_x, valid_y) if development else None)
            bundle["risk"] = risk_model
            point, risk = predict(bundle, valid_x)
            rows.append(score(valid_y, point, seasonal, train_y, risk).assign(model=candidate, fold=name))
            pred = prediction_frame(valid_x, point, risk).join(valid_y)
            predictions.append(pred.assign(model=candidate, fold=name))
            for row in getattr(bundle["model"], "curves", []):
                curves.append(dict(row, model=candidate, fold=name))

    with threadpool_limits(limits=2):
        for name, start, end in DEVELOPMENT:
            run_fold(name, start, end, True)
        dev = pd.concat(rows).groupby("model")["relative_mae"].mean().sort_values()
        selected = dev.index[0]
        dev.to_csv(out / "development_model_selection.csv")
        (out / "selection.json").write_text(json.dumps({"selected": selected, "folds": ["august", "september"],
                                                        "criterion": "Mean per-market MAE / seasonal MAE"}),
                                           encoding="utf-8")
        LOG.info("Development selected %s (%.4f)", selected, dev.iloc[0])
        run_fold(*OCTOBER, development=False)
        future = features.loc[features.index >= "2026-11-01"]
        first_asof = future[ASOF].min()
        train_y = training_labels(labels, first_asof, args.label_delay_minutes)
        train_x = features.loc[train_y.index]
        audit["folds"]["november"] = {
            "train_n": len(train_y), "valid_n": len(future),
            "train_last_target": str(train_y.index.max()), "first_asof": str(first_asof),
            "assumed_latest_label_availability": str(train_y.index.max() + pd.Timedelta(minutes=30 + args.label_delay_minutes)),
        }
        bundle = fit(selected, config, train_x, train_y)
        bundle.update({
            "risk": SpikeRisk().fit(train_x[FULL], train_y), "lead_hours": args.lead_hours,
            "uses_offers": selected == "hgb_offers",
        })
        point, risk = predict(bundle, future)
        handoff = future if bundle["uses_offers"] else future.drop(columns=OFFER_PUB, errors="ignore")
        prediction_frame(handoff, point, risk).assign(model_version=selected).to_csv(out / "november_predictions.csv")
        joblib.dump(bundle, out / "model.joblib")

    metrics = pd.concat(rows, ignore_index=True)
    metrics.to_csv(out / "metrics_by_market.csv", index=False)
    curves = pd.DataFrame(curves)
    curves.to_csv(out / "training_curves.csv", index=False)
    learning_plot(curves, out)
    all_predictions = pd.concat(predictions)
    all_predictions.to_csv(out / "backtest_predictions.csv")
    october = metrics.loc[metrics.fold == OCTOBER[0]]
    plot_metric_table(october, out / "metrics_table.png", title="October retrospective MAE by market")
    chosen = all_predictions.loc[(all_predictions.fold == OCTOBER[0]) & (all_predictions.model == selected)]
    for suffix, subset in [("october", chosen), ("spike_day", chosen.loc["2026-10-12"])]:
        plot_overlay(subset.reset_index(), subset[PRED].to_numpy(), out / f"price_overlay_{suffix}.png",
                     f"{selected} | October retrospective | {suffix}")

    audit["assumed_label_release"] = f"period end plus {args.label_delay_minutes} minutes; no release field supplied"
    audit["risk_alert_threshold"] = ALERT_THRESHOLD
    audit["november_train_p99"] = dict(zip(TARGETS, bundle["risk"].thresholds.tolist()))
    audit["model_inputs"] = {name: cols for name, (_, cols) in config.items()}
    audit["versions"] = {"python": sys.version, "pandas": pd.__version__, "numpy": np.__version__,
                         "scikit_learn": sklearn.__version__, "git_revision": git_revision(ROOT), "seed": SEED}
    inputs = SOURCE_FILES if not args.without_offers else {k: v for k, v in SOURCE_FILES.items() if not k.startswith("offers")}
    audit["sha256"] = {}
    for role, source in inputs.items():
        digest = hashlib.sha256()
        with (args.data_root / source).open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        audit["sha256"][role] = digest.hexdigest()
    (out / "audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    LOG.info("Complete in %.1fs, selected=%s, wrote %d November predictions", time.perf_counter() - started,
             selected, len(future))


if __name__ == "__main__":
    main()
