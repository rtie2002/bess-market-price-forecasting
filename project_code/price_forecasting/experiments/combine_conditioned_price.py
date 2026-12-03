"""Combine the conditioned four-price TCN with the saved causal margin gate.

Both checkpoints use the same chronological training/validation/test protocol.
No October label enters this combination rule or its fixed price medians.
"""

import argparse
import json
import subprocess
import sys

import numpy as np
import pandas as pd

from dataset_preprocessing import PRICE_COLUMNS
from margin_expert import HERE, adjust_prices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--blend", type=float, default=1.0,
                        help="Conditioned TCN share; remainder is original TCN")
    parser.add_argument("--margin-run", default="margin_tcn_expert_2p5m")
    args = parser.parse_args()
    if not 0.0 <= args.blend <= 1.0:
        parser.error("--blend must be between 0 and 1")
    price_dir = HERE / "outputs" / "tcn_current_conditioned"
    original_price_dir = HERE / "outputs" / "split_2p5m_0p5m"
    margin_dir = HERE / "outputs" / args.margin_run
    out_name = ("conditioned_plus_margin" if args.blend == 1.0
                else f"conditioned_blend_{args.blend:g}_plus_margin")
    if args.margin_run != "margin_tcn_expert_2p5m":
        out_name += "_" + args.margin_run
    out = HERE / "outputs" / out_name
    out.mkdir(parents=True, exist_ok=True)
    settings = json.loads((margin_dir / "backtest_settings.json").read_text(encoding="utf-8"))
    severe = np.array([settings["scarcity_expert_training_medians_sgd_mwh"][name]
                       for name in PRICE_COLUMNS])
    thresholds = (pd.read_csv(margin_dir / "metrics.csv")
                  .query("split == 'test' and method == 'TCN_plus_margin'")
                  .set_index("market")["train_p99_threshold"])
    metrics = []
    for split in ("valid", "test"):
        price = pd.read_csv(price_dir / f"{split}_predictions.csv")
        original_price = pd.read_csv(original_price_dir / f"{split}_predictions.csv")
        margin = pd.read_csv(margin_dir / f"{split}_predictions.csv")
        if (not price.period_sgt.equals(margin.period_sgt)
                or not price.period_sgt.equals(original_price.period_sgt)):
            raise ValueError("Price and margin timestamps do not align")
        actual = price[[f"actual_{name}" for name in PRICE_COLUMNS]].to_numpy()
        conditioned = price[[f"predicted_{name}" for name in PRICE_COLUMNS]].to_numpy()
        original = original_price[[f"predicted_{name}" for name in PRICE_COLUMNS]].to_numpy()
        base = args.blend * conditioned + (1.0 - args.blend) * original
        predicted_margin = margin.predicted_capacity_margin_mw.to_numpy()
        adjusted, triggered = adjust_prices(base, predicted_margin, severe)
        result = pd.DataFrame({"period_sgt": price.period_sgt,
                               "predicted_capacity_margin_mw": predicted_margin,
                               "margin_expert_activated": triggered})
        for k, name in enumerate(PRICE_COLUMNS):
            result[f"actual_{name}"] = actual[:, k]
            result[f"baseline_{name}"] = base[:, k]
            result[f"predicted_{name}"] = adjusted[:, k]
            spike = actual[:, k] >= thresholds[name]
            for method, estimate in (("TCN", base[:, k]),
                                     ("TCN_plus_margin", adjusted[:, k])):
                residual = estimate - actual[:, k]
                error = np.abs(residual)
                metrics.append({"split": split, "method": method, "market": name,
                                "n": len(error), "mae_sgd_mwh": error.mean(),
                                "rmse_sgd_mwh": np.sqrt(np.mean(residual**2)),
                                "train_p99_threshold": thresholds[name],
                                "spike_n": int(spike.sum()),
                                "spike_mae_sgd_mwh": error[spike].mean() if spike.any() else np.nan,
                                "activated_n": int(triggered.sum())})
        result.to_csv(out / f"{split}_predictions.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    (out / "settings.json").write_text(json.dumps({
        "price_run": str(price_dir), "margin_run": str(margin_dir),
        "conditioned_tcn_weight": args.blend,
        "margin_gate_mw": 0.0, "training_last_period": settings["training_last_period"],
        "november_not_generated": True,
    }, indent=2), encoding="utf-8")
    subprocess.run([sys.executable, str(HERE / "plot_results.py"), str(out),
                    "margin_expert"], check=True)
    print(f"Saved conditioned price + margin to {out}")


if __name__ == "__main__":
    main()
