"""Train both forecast architectures for each seed and score identical October periods."""

import argparse
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from dataset_preprocessing import PRICE_COLUMNS, PRICE_CSV
from run_forecast import HERE, command, load_forecast


def evaluate(seed, reference, forecasts, thresholds, margin, seconds, method):
    actual = reference[[f"actual_{name}" for name in PRICE_COLUMNS]]
    predicted = forecasts[[f"predicted_{name}" for name in PRICE_COLUMNS]]
    activated = forecasts.margin_expert_activated.to_numpy(dtype=bool)
    rows = []
    for k, name in enumerate(PRICE_COLUMNS):
        y = actual.iloc[:, k].to_numpy()
        error = np.abs(y - predicted.iloc[:, k].to_numpy())
        spike = y >= thresholds[name]
        rows.append({"seed": seed, "method": method, "market": name, "mae": error.mean(),
                     "spike_mae": error[spike].mean(), "spike_n": int(spike.sum()),
                     "caught": int((margin & activated).sum()), "scarce_n": int(margin.sum()),
                     "false_alarms": int((~margin & activated).sum()), "seconds": seconds})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[11, 27, 99])
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("This comparison requires CUDA")
    out = HERE / "outputs" / "paired_gpu_comparison"
    out.mkdir(parents=True, exist_ok=True)
    margins = pd.read_csv(PRICE_CSV, usecols=["period_sgt", "raw_capacity_margin_mw"])
    margins.period_sgt = pd.to_datetime(margins.period_sgt, utc=True).dt.tz_convert("Asia/Singapore")
    margins = margins.set_index("period_sgt", verify_integrity=True)
    energy = f"predicted_{PRICE_COLUMNS[0]}"
    metrics = []
    for i, seed in enumerate(args.seeds):
        print(f"=== Paired CUDA run, seed {seed} ===", flush=True)
        price_1h, price_05h, margin_1h, shared = [
            f"paired_gpu_{seed}_{suffix}" for suffix in ("price_1h", "price_05h", "margin_1h", "shared")
        ]
        flags = ["--seed", str(seed), "--backtest-only"]
        start = perf_counter()
        # Alternate run order so machine warm-up is not always assigned to one model.
        shared_first = i % 2 == 1
        if shared_first:
            command("shared_train.py", *flags, "--device", "cuda", "--run-name", shared)
        shared_seconds = perf_counter() - start if shared_first else 0.0
        start = perf_counter()
        command("train.py", *flags, "--skip-plots", "--forecast-lead-hours", "1", "--run-name", price_1h)
        command("train.py", *flags, "--skip-plots", "--forecast-lead-hours", "0.5", "--run-name", price_05h)
        command("margin_expert.py", *flags, "--skip-plots", "--forecast-lead-hours", "1",
                "--base-run", price_1h, "--run-name", margin_1h)
        separate_seconds = perf_counter() - start
        if not shared_first:
            start = perf_counter()
            command("shared_train.py", *flags, "--device", "cuda", "--run-name", shared)
            shared_seconds = perf_counter() - start

        separate = load_forecast(margin_1h, "test_predictions.csv")
        latest = load_forecast(price_05h, "test_predictions.csv")
        joint = load_forecast(shared, "test_predictions.csv")
        for frame in (latest, joint):
            if not frame.index.equals(separate.index):
                raise ValueError("Forecasts do not share an October time axis")
            labels = [f"actual_{name}" for name in PRICE_COLUMNS]
            if not np.allclose(frame[labels], separate[labels], atol=0.001, rtol=0):
                raise ValueError("Forecasts do not share the same October target prices")
        separate[energy] = separate[energy].where(separate.margin_expert_activated, latest[energy])
        thresholds = pd.read_csv(HERE / "outputs" / price_1h / "metrics.csv").query(
            "split == 'test'"
        ).set_index("market")["train_p99_threshold"]
        scarce = margins.loc[separate.index].raw_capacity_margin_mw.to_numpy() < 0
        pair = []
        for name, frame, seconds in (("Separate", separate, separate_seconds), ("Shared", joint, shared_seconds)):
            pair.extend(evaluate(seed, separate, frame, thresholds, scarce, seconds, name))
        metrics.extend(pair)
        pd.DataFrame(metrics).to_csv(out / "paired_metrics.csv", index=False)
        waveforms = pd.DataFrame(index=separate.index)
        for market in PRICE_COLUMNS:
            waveforms[f"actual_{market}"] = separate[f"actual_{market}"]
            waveforms[f"separate_{market}"] = separate[f"predicted_{market}"]
            waveforms[f"shared_{market}"] = joint[f"predicted_{market}"]
        waveforms.to_csv(out / f"seed_{seed}_predictions.csv")
        print(pd.DataFrame(pair).round(3).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
