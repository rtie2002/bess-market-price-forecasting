"""Leakage-safe baseline experiments for the four BESS market prices.

The script intentionally starts with tabular models.  With only four months of
training targets, a small and transparent benchmark is required before a neural
network or a causal convolutional window can be justified.

Run from the repository root:
    python project_code/price_forecasting/run_baselines.py

The protocol follows EXPERIMENT_PLAN.md: a 2-hour pre-dispatch forecast is used
for every target half-hour; July->August and July-August->September select a
model; October is reported as a held-out local backtest; the selected model is
then refit on July-October to produce November predictions.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import matplotlib

# The training machine is accessed through SSH and has no desktop event loop.
# Select a file-only backend before importing pyplot so PNG generation is stable.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


TARGETS = [
    "energy_price_sgd_mwh",
    "primary_price_sgd_mwh_equiv",
    "contingency_price_sgd_mwh_equiv",
    "regulation_price_sgd_mwh_equiv",
]
TARGET_LABELS = ["Energy", "Primary", "Contingency", "Regulation"]
TARGET_COLORS = ["#2563eb", "#059669", "#d97706", "#9333ea"]
BASE_NUMERIC = [
    "forecast_load_mw",
    "forecast_solar_mw",
    "known_outage_mw_at_issue",
    "forecast_net_demand_mw",
]
CALENDAR_FEATURES = [
    "slot",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "is_weekend",
]
LAG_FEATURES = [
    "net_demand_lag_1",
    "net_demand_lag_4",
    "net_demand_lag_48",
    "net_demand_mean_4",
    "net_demand_mean_48",
]
FEATURES = BASE_NUMERIC + CALENDAR_FEATURES + LAG_FEATURES


@dataclass
class TargetTransform:
    """Robust, invertible target scale fitted only on a training fold."""

    median: float
    scale: float

    @classmethod
    def fit(cls, values: pd.Series) -> "TargetTransform":
        median = float(values.median())
        q25, q75 = values.quantile([0.25, 0.75])
        return cls(median=median, scale=max(float(q75 - q25), 1e-6))

    def forward(self, values: np.ndarray) -> np.ndarray:
        return np.arcsinh((values - self.median) / self.scale)

    def inverse(self, values: np.ndarray) -> np.ndarray:
        return self.median + self.scale * np.sinh(values)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def parse_sgt(values: pd.Series) -> pd.Series:
    return (
        pd.to_datetime(values, utc=True)
        .dt.tz_convert("Asia/Singapore")
        .dt.tz_localize(None)
    )


def load_samples(data_root: Path, lead_hours: float) -> pd.DataFrame:
    train_dir = data_root / "(Part 1) Phase_1_Competition_Training_Datasets"
    forecasts = pd.read_csv(train_dir / "training_pre_dispatch_forecasts.csv")
    prices = pd.read_csv(train_dir / "training_market_clearing_prices.csv")

    forecasts["target_period_sgt"] = parse_sgt(forecasts["period_sgt"])
    forecasts["issue_time_sgt"] = parse_sgt(forecasts["issue_time_sgt"])
    forecasts = forecasts.loc[np.isclose(forecasts["lead_hours"], lead_hours)].copy()
    forecasts["asof_sgt"] = forecasts["target_period_sgt"] - pd.Timedelta(hours=lead_hours)
    if not (forecasts["issue_time_sgt"] <= forecasts["asof_sgt"]).all():
        raise ValueError("A forecast issue time is later than its prediction as-of time.")
    if forecasts["target_period_sgt"].duplicated().any():
        raise ValueError("The selected lead time has duplicate target periods.")

    prices["target_period_sgt"] = parse_sgt(prices["period_sgt"])
    if prices["target_period_sgt"].duplicated().any():
        raise ValueError("Market-price labels have duplicate target periods.")

    keep_x = [
        "target_period_sgt",
        "asof_sgt",
        "issue_time_sgt",
        "lead_hours",
        "forecast_load_mw",
        "forecast_solar_mw",
        "known_outage_mw_at_issue",
    ]
    frame = forecasts[keep_x].merge(
        prices[["target_period_sgt", *TARGETS]], on="target_period_sgt", validate="one_to_one"
    )
    return engineer_features(frame).sort_values("target_period_sgt").reset_index(drop=True)


def load_november(data_root: Path, lead_hours: float) -> pd.DataFrame:
    test_path = data_root / "Phase_1_Competition_Test_Dataset" / "november_pre_dispatch_forecasts.csv"
    history_path = data_root / "(Part 1) Phase_1_Competition_Training_Datasets" / "training_pre_dispatch_forecasts.csv"
    forecasts = pd.read_csv(test_path)
    history = pd.read_csv(history_path)
    for data in (history, forecasts):
        data["target_period_sgt"] = parse_sgt(data["period_sgt"])
        data["issue_time_sgt"] = parse_sgt(data["issue_time_sgt"])
    forecasts = forecasts.loc[np.isclose(forecasts["lead_hours"], lead_hours)].copy()
    history = history.loc[np.isclose(history["lead_hours"], lead_hours)].copy()
    forecasts["asof_sgt"] = forecasts["target_period_sgt"] - pd.Timedelta(hours=lead_hours)
    history["asof_sgt"] = history["target_period_sgt"] - pd.Timedelta(hours=lead_hours)
    if not (forecasts["issue_time_sgt"] <= forecasts["asof_sgt"]).all():
        raise ValueError("A November forecast issue time is later than its as-of time.")
    if forecasts["target_period_sgt"].duplicated().any():
        raise ValueError("November has duplicate target periods for the chosen lead time.")
    # Retain October forecast X only to give the first November causal windows
    # their legal 24-hour context. No October labels enter this construction.
    shared_columns = [
        "target_period_sgt",
        "asof_sgt",
        "issue_time_sgt",
        "lead_hours",
        "forecast_load_mw",
        "forecast_solar_mw",
        "known_outage_mw_at_issue",
    ]
    november_start = forecasts["target_period_sgt"].min()
    combined = pd.concat([history[shared_columns], forecasts[shared_columns]], ignore_index=True).sort_values("target_period_sgt")
    combined = engineer_features(combined)
    return combined.loc[combined["target_period_sgt"] >= november_start].reset_index(drop=True)


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    stamp = frame["target_period_sgt"]
    frame["forecast_net_demand_mw"] = frame["forecast_load_mw"] - frame["forecast_solar_mw"]
    frame["slot"] = stamp.dt.hour * 2 + stamp.dt.minute // 30
    frame["hour_sin"] = np.sin(2 * np.pi * frame["slot"] / 48)
    frame["hour_cos"] = np.cos(2 * np.pi * frame["slot"] / 48)
    frame["day_of_week"] = stamp.dt.day_of_week
    frame["dow_sin"] = np.sin(2 * np.pi * frame["day_of_week"] / 7)
    frame["dow_cos"] = np.cos(2 * np.pi * frame["day_of_week"] / 7)
    frame["is_weekend"] = (frame["day_of_week"] >= 5).astype(int)

    # These use only earlier target periods. At t-2h, their 2-hour pre-dispatch
    # versions were already issued, so they are legal X features.
    net = frame["forecast_net_demand_mw"]
    frame["net_demand_lag_1"] = net.shift(1)
    frame["net_demand_lag_4"] = net.shift(4)
    frame["net_demand_lag_48"] = net.shift(48)
    frame["net_demand_mean_4"] = net.shift(1).rolling(4, min_periods=1).mean()
    frame["net_demand_mean_48"] = net.shift(1).rolling(48, min_periods=1).mean()
    return frame


def split_month(frame: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    return frame.loc[(frame["target_period_sgt"] >= start) & (frame["target_period_sgt"] < end)].copy()


def seasonal_median(train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    """Slot/weekend median baseline with slot and global fallbacks."""
    by_slot_weekend = train.groupby(["slot", "is_weekend"])[TARGETS].median()
    by_slot = train.groupby("slot")[TARGETS].median()
    global_median = train[TARGETS].median()
    predictions = []
    for _, row in test.iterrows():
        key = (row["slot"], row["is_weekend"])
        if key in by_slot_weekend.index:
            predictions.append(by_slot_weekend.loc[key].to_numpy(dtype=float))
        elif row["slot"] in by_slot.index:
            predictions.append(by_slot.loc[row["slot"]].to_numpy(dtype=float))
        else:
            predictions.append(global_median.to_numpy(dtype=float))
    return np.vstack(predictions)


def make_model(name: str) -> Any:
    if name == "ridge":
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
                ("model", Ridge(alpha=10.0)),
            ]
        )
    if name in {"hgb", "hgb_spike_weighted"}:
        return Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        learning_rate=0.05,
                        max_leaf_nodes=15,
                        min_samples_leaf=20,
                        l2_regularization=1.0,
                        max_iter=300,
                        early_stopping=False,
                        random_state=20261201,
                    ),
                ),
            ]
        )
    raise ValueError(f"Unknown model: {name}")


def fit_predict(name: str, train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, dict[str, Any]]:
    if name == "seasonal_median":
        return seasonal_median(train, test), {"model": "seasonal_median"}

    x_train = train[FEATURES]
    x_test = test[FEATURES]
    predicted = np.empty((len(test), len(TARGETS)), dtype=float)
    models: dict[str, Any] = {}
    for column_index, target in enumerate(TARGETS):
        transform = TargetTransform.fit(train[target])
        y_scaled = transform.forward(train[target].to_numpy(dtype=float))
        model = make_model(name)
        if name == "hgb_spike_weighted":
            p95 = float(train[target].quantile(0.95))
            sample_weight = np.where(train[target].to_numpy() >= p95, 3.0, 1.0)
            model.fit(x_train, y_scaled, model__sample_weight=sample_weight)
        else:
            model.fit(x_train, y_scaled)
        predicted[:, column_index] = transform.inverse(model.predict(x_test))
        models[target] = {"model": model, "transform": transform}
    return predicted, {"model": name, "features": FEATURES, "targets": models}


def compute_metrics(actual: np.ndarray, predicted: np.ndarray, naive: np.ndarray, train: pd.DataFrame) -> pd.DataFrame:
    records = []
    for index, target in enumerate(TARGETS):
        error = actual[:, index] - predicted[:, index]
        baseline_error = actual[:, index] - naive[:, index]
        p95, p99 = train[target].quantile([0.95, 0.99])
        spike95 = actual[:, index] >= p95
        spike99 = actual[:, index] >= p99
        records.append(
            {
                "market": TARGET_LABELS[index],
                "target_column": target,
                "n": len(actual),
                "mae": float(np.mean(np.abs(error))),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "median_ae": float(np.median(np.abs(error))),
                "naive_mae": float(np.mean(np.abs(baseline_error))),
                "skill_vs_seasonal": float(1 - np.mean(np.abs(error)) / np.mean(np.abs(baseline_error))),
                "train_p95": float(p95),
                "train_p99": float(p99),
                "n_p95": int(spike95.sum()),
                "n_p99": int(spike99.sum()),
                "mae_p95": float(np.mean(np.abs(error[spike95]))) if spike95.any() else np.nan,
                "mae_p99": float(np.mean(np.abs(error[spike99]))) if spike99.any() else np.nan,
            }
        )
    return pd.DataFrame.from_records(records)


def fit_fold(name: str, train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, dict[str, Any]]:
    naive = seasonal_median(train, test)
    predicted, artifact = fit_predict(name, train, test)
    metrics = compute_metrics(test[TARGETS].to_numpy(), predicted, naive, train)
    metrics["model"] = name
    return metrics, predicted, artifact


def plot_metric_table(metrics: pd.DataFrame, path: Path, title: str = "October held-out MAE by market") -> None:
    table = metrics.pivot(index="model", columns="market", values="mae").reindex(columns=TARGET_LABELS)
    skills = metrics.pivot(index="model", columns="market", values="skill_vs_seasonal").reindex(columns=TARGET_LABELS)
    labels = [[f"{table.loc[row, col]:.2f}\n({skills.loc[row, col]:+.1%})" for col in table.columns] for row in table.index]
    fig, ax = plt.subplots(figsize=(11, 2.3 + 0.55 * len(table)))
    colors = skills.to_numpy()
    image = ax.imshow(colors, cmap="RdYlGn", vmin=-1, vmax=1)
    ax.set_xticks(range(len(table.columns)), table.columns)
    ax.set_yticks(range(len(table.index)), table.index)
    ax.set_title(f"{title}\nCell: MAE (skill vs seasonal median)")
    for i, row in enumerate(labels):
        for j, label in enumerate(row):
            ax.text(j, i, label, ha="center", va="center", fontsize=9)
    fig.colorbar(image, ax=ax, label="Skill vs seasonal median (color clipped to ±100%)")
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_overlay(frame: pd.DataFrame, prediction: np.ndarray, path: Path, title: str) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15, 8), sharex=True)
    for index, axis in enumerate(axes.flat):
        target = TARGETS[index]
        axis.plot(frame["target_period_sgt"], frame[target], color="#111827", linewidth=1.3, label="Actual")
        axis.plot(frame["target_period_sgt"], prediction[:, index], color=TARGET_COLORS[index], linewidth=1.0, label="Prediction")
        axis.set_title(TARGET_LABELS[index])
        axis.set_ylabel("S$/MWh" if index == 0 else "S$/MWh equiv.")
        axis.grid(alpha=0.25)
        axis.legend(loc="upper left", fontsize=8)
    fig.suptitle(title)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_error_by_calendar(frame: pd.DataFrame, prediction: np.ndarray, path: Path) -> None:
    figure, axes = plt.subplots(2, 2, figsize=(15, 8), sharex=True)
    errors = np.abs(frame[TARGETS].to_numpy() - prediction)
    hour = frame["target_period_sgt"].dt.hour
    for index, axis in enumerate(axes.flat):
        grouped = pd.DataFrame({"hour": hour, "error": errors[:, index]}).groupby("hour")["error"].mean()
        axis.bar(grouped.index, grouped.values, color=TARGET_COLORS[index], alpha=0.85)
        axis.set_title(TARGET_LABELS[index])
        axis.set_ylabel("MAE")
        axis.set_xticks(range(0, 24, 3))
        axis.grid(axis="y", alpha=0.25)
    figure.suptitle("October held-out MAE by hour of day")
    figure.tight_layout()
    figure.savefig(path, dpi=180)
    plt.close(figure)


def git_revision(root: Path) -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    except Exception:
        return "unknown"


def save_run_log(output_dir: Path, selected: str, metrics: pd.DataFrame, lead_hours: float, root: Path) -> None:
    selected_metrics = metrics.loc[metrics["model"] == selected]
    report_columns = ["market", "mae", "rmse", "median_ae", "skill_vs_seasonal", "n_p95", "mae_p95", "n_p99", "mae_p99"]
    report = selected_metrics[report_columns].round(4)
    markdown_rows = [
        "| " + " | ".join(report_columns) + " |",
        "| " + " | ".join(["---"] * len(report_columns)) + " |",
    ]
    markdown_rows.extend(
        "| " + " | ".join(str(value) for value in row) + " |" for row in report.itertuples(index=False, name=None)
    )
    lines = [
        "# Baseline experiment run",
        "",
        f"- Generated (UTC): {datetime.now(timezone.utc).isoformat()}",
        f"- Git revision: `{git_revision(root)}`",
        f"- Prediction lead: {lead_hours} hours",
        f"- Development-selected model: `{selected}`",
        "- Model selection uses August and September only; October remains the local held-out backtest.",
        "- Actual load/solar, capacity margin, unmet requirements and contemporaneous prices were not input features.",
        "",
        "## October selected-model metrics",
        "",
        *markdown_rows,
        "",
        "## Artefacts",
        "",
        "- `metrics_by_market.csv`: every model and fold",
        "- `price_overlay_october.png`: actual versus selected-model predictions",
        "- `price_overlay_spike_day.png`: actual versus selected-model predictions on 2026-10-12",
        "- `error_by_hour_weekday.png`: selected-model October MAE by hour",
        "- `november_predictions.csv`: 1,440 unlabelled inference rows",
    ]
    (output_dir / "RUN_LOG.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (output_dir / "training_curves_not_applicable.md").write_text(
        "This run contains deterministic scikit-learn baselines, not epoch-trained neural networks. "
        "Training/validation loss curves will be produced only after the MLP/TCN stage.\n",
        encoding="utf-8",
    )


def choose_model(development_metrics: pd.DataFrame) -> str:
    grouped = development_metrics.assign(relative_mae=development_metrics["mae"] / development_metrics["naive_mae"])
    summary = grouped.groupby("model")["relative_mae"].mean().sort_values()
    return str(summary.index[0])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=repo_root())
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "outputs" / "baseline_v1")
    parser.add_argument("--lead-hours", type=float, default=2.0)
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    full = load_samples(args.data_root, args.lead_hours)
    folds = {
        "dev_a_jul_to_aug": (split_month(full, "2026-07-01", "2026-08-01"), split_month(full, "2026-08-01", "2026-09-01")),
        "dev_b_jul_aug_to_sep": (split_month(full, "2026-07-01", "2026-09-01"), split_month(full, "2026-09-01", "2026-10-01")),
        "heldout_jul_sep_to_oct": (split_month(full, "2026-07-01", "2026-10-01"), split_month(full, "2026-10-01", "2026-11-01")),
    }
    model_names = ["seasonal_median", "ridge", "hgb", "hgb_spike_weighted"]
    all_metrics: list[pd.DataFrame] = []
    heldout_predictions: dict[str, np.ndarray] = {}
    heldout_artifacts: dict[str, dict[str, Any]] = {}
    for fold_name, (train, test) in folds.items():
        for model_name in model_names:
            metrics, prediction, artifact = fit_fold(model_name, train, test)
            metrics["fold"] = fold_name
            all_metrics.append(metrics)
            if fold_name == "heldout_jul_sep_to_oct":
                heldout_predictions[model_name] = prediction
                heldout_artifacts[model_name] = artifact

    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics.to_csv(output_dir / "metrics_by_market.csv", index=False)
    development_metrics = metrics.loc[metrics["fold"].str.startswith("dev_")].copy()
    selected = choose_model(development_metrics)

    october_train, october_test = folds["heldout_jul_sep_to_oct"]
    selected_prediction = heldout_predictions[selected]
    heldout = october_test[["target_period_sgt", "asof_sgt", *TARGETS]].copy()
    for index, target in enumerate(TARGETS):
        heldout[f"{target}_pred"] = selected_prediction[:, index]
        heldout[f"{target}_error"] = heldout[target] - heldout[f"{target}_pred"]
    heldout.to_csv(output_dir / "october_predictions.csv", index=False)

    plot_metric_table(metrics.loc[metrics["fold"] == "heldout_jul_sep_to_oct"], output_dir / "metrics_table.png")
    plot_overlay(october_test, selected_prediction, output_dir / "price_overlay_october.png", f"October held-out: {selected}")
    spike_day = october_test.loc[october_test["target_period_sgt"].dt.date == pd.Timestamp("2026-10-12").date()]
    spike_mask = october_test["target_period_sgt"].dt.date == pd.Timestamp("2026-10-12").date()
    plot_overlay(spike_day, selected_prediction[spike_mask], output_dir / "price_overlay_spike_day.png", f"Spike day 2026-10-12: {selected}")
    plot_error_by_calendar(october_test, selected_prediction, output_dir / "error_by_hour_weekday.png")

    # Refit on every labelled period, then make the November hand-off file.
    november = load_november(args.data_root, args.lead_hours)
    november_prediction, final_artifact = fit_predict(selected, full, november)
    november_output = november[["target_period_sgt", "asof_sgt", "lead_hours"]].copy()
    prediction_columns = [
        "energy_price_pred_sgd_mwh",
        "primary_price_pred_sgd_mwh_equiv",
        "contingency_price_pred_sgd_mwh_equiv",
        "regulation_price_pred_sgd_mwh_equiv",
    ]
    for index, column in enumerate(prediction_columns):
        november_output[column] = november_prediction[:, index]
    november_output["model_version"] = f"baseline_v1_{selected}"
    november_output.to_csv(output_dir / "november_predictions.csv", index=False)
    joblib.dump(final_artifact, output_dir / "final_model.joblib")

    manifest = {
        "git_revision": git_revision(repo_root()),
        "lead_hours": args.lead_hours,
        "features": FEATURES,
        "targets": TARGETS,
        "models": model_names,
        "selected_from_development_folds": selected,
        "folds": {name: {"train_n": len(train), "test_n": len(test)} for name, (train, test) in folds.items()},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    (output_dir / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    save_run_log(output_dir, selected, metrics.loc[metrics["fold"] == "heldout_jul_sep_to_oct"], args.lead_hours, repo_root())
    print(f"Completed baseline_v1. Development-selected model: {selected}")
    print(f"Results: {output_dir}")


if __name__ == "__main__":
    main()
