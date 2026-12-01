"""Report point errors and the frequency, rank and magnitude of spike alerts."""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from data import MARKETS
from run_baselines import plot_metric_table, plot_overlay, plt

ALERT_THRESHOLD = .15


def score(y, prediction, seasonal, fitting_y, risk):
    result = []
    q95, q99 = fitting_y.quantile([.95, .99]).to_numpy()
    for j, market in enumerate(MARKETS):
        actual = y.iloc[:, j].to_numpy()
        errors = prediction[:, j] - actual
        high, extreme = actual > q95[j], actual > q99[j]
        flags = prediction[:, j] > q99[j]
        alerts = risk[:, j] >= ALERT_THRESHOLD
        tp = int((extreme & flags).sum())
        alert_tp = int((extreme & alerts).sum())
        result.append({
            "market": market, "n": len(actual), "mae": np.abs(errors).mean(),
            "rmse": np.sqrt(np.square(errors).mean()), "bias": errors.mean(),
            "naive_mae": np.abs(seasonal[:, j] - actual).mean(),
            "train_p95": q95[j], "train_p99": q99[j],
            "n_p95": int(high.sum()), "n_p99": int(extreme.sum()),
            "mae_p95": np.abs(errors[high]).mean() if high.any() else np.nan,
            "mae_p99": np.abs(errors[extreme]).mean() if extreme.any() else np.nan,
            "bias_p99": errors[extreme].mean() if extreme.any() else np.nan,
            "point_tp": tp, "point_fp": int(flags.sum()) - tp, "point_fn": int(extreme.sum()) - tp,
            "risk_tp": alert_tp, "risk_fp": int(alerts.sum()) - alert_tp,
            "risk_fn": int(extreme.sum()) - alert_tp,
            "risk_precision": alert_tp / alerts.sum() if alerts.any() else np.nan,
            "risk_recall": alert_tp / extreme.sum() if extreme.any() else np.nan,
            "risk_ap": average_precision_score(extreme, risk[:, j]) if extreme.any() else np.nan,
            "risk_brier": np.square(risk[:, j] - extreme).mean(),
        })
    scores = pd.DataFrame(result)
    scores["relative_mae"] = scores["mae"] / scores["naive_mae"]
    scores["skill_vs_seasonal"] = 1 - scores["relative_mae"]
    return scores


def learning_plot(curves, output):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, (fold, frame) in zip(axes, curves.groupby("fold")):
        for name, rows in frame.groupby("model"):
            ax.plot(rows.epoch, rows.train_mse, label=f"{name} train")
            ax.plot(rows.epoch, rows.validation_mse, "--", label=f"{name} validation")
        ax.set(title=fold.title(), xlabel="Epoch", ylabel="MSE (transformed targets)")
        ax.set_yscale("log")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=160)
    plt.close(fig)
