import json
from pathlib import Path
import numpy as np
import pandas as pd
root = Path("project_code/price_forecasting/outputs")
runs = [root / ("gpu_margin_shift_aug_" + suffix) for suffix in ("2h", "seed7", "seed99")]
out = root / "gpu_margin_ensemble"
out.mkdir(exist_ok=True)
settings = [json.loads((run / "backtest_settings.json").read_text()) for run in runs]
key = "scarcity_expert_training_medians_sgd_mwh"
assert all(s[key] == settings[0][key] and s["training_last_period"] == settings[0]["training_last_period"] for s in settings)
metrics = pd.read_csv(runs[0] / "metrics.csv")
margin_file = next(Path.cwd().glob("*/training_market_clearing_prices.csv"))
truth = pd.read_csv(margin_file, usecols=["period_sgt", "raw_capacity_margin_mw"])
truth["period_sgt"] = pd.to_datetime(truth.period_sgt, utc=True)
rows = []
for split in ("valid", "test"):
    frames = [pd.read_csv(run / f"{split}_predictions.csv") for run in runs]
    frame = frames[0].copy()
    check = ["period_sgt"] + [c for c in frame if c.startswith(("actual_", "baseline_"))]
    assert all(other[check].equals(frame[check]) for other in frames)
    margin = np.mean([other.predicted_capacity_margin_mw for other in frames], axis=0)
    actual_margin = pd.to_datetime(frame.period_sgt, utc=True).map(truth.set_index("period_sgt").raw_capacity_margin_mw)
    assert actual_margin.notna().all()
    gate = margin < 0
    frame["predicted_capacity_margin_mw"] = margin
    frame["margin_expert_activated"] = gate
    for row in metrics.query("split == @split and method == 'TCN_plus_margin'").to_dict("records"):
        market = row["market"]
        actual = frame[f"actual_{market}"]
        prediction = np.where(gate, settings[0][key][market], frame[f"baseline_{market}"])
        frame[f"predicted_{market}"] = prediction
        error = prediction - actual
        spike = actual >= row["train_p99_threshold"]
        row.update(mae_sgd_mwh=error.abs().mean(), rmse_sgd_mwh=np.sqrt(error.pow(2).mean()),
                   bias_sgd_mwh=error.mean(), spike_mae_sgd_mwh=error[spike].abs().mean(),
                   margin_mae_mw=np.abs(margin - actual_margin).mean(), activated_n=gate.sum(),
                   activated_true_negative_margin_n=(gate & (actual_margin < 0)).sum(),
                   activated_nonnegative_margin_n=(gate & (actual_margin >= 0)).sum())
        rows.append(row)
    frame.to_csv(out / f"{split}_predictions.csv", index=False)
summary = pd.DataFrame(rows)
summary.to_csv(out / "metrics.csv", index=False)
print(summary.query("split == 'test'")[["market","mae_sgd_mwh","spike_mae_sgd_mwh","activated_true_negative_margin_n","activated_nonnegative_margin_n"]].to_string(index=False))
