"""Train the shared four-market TCN from scratch and export its November forecast."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent
OUTPUTS = HERE / "outputs"
PRICE_1H = "tcn_lead_1h"
PRICE_05H = "tcn_lead_0p5"
MARGIN_1H = "margin_lead_1h"
OUT = OUTPUTS / "combined_forecast"
SHARED_OUT = OUTPUTS / "shared_price_margin"


def command(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *args], cwd=HERE, check=True)


def train_best_pipeline(backtest_only):
    # Omit each child's export/refit-only flags so it fits fresh weights.
    options = ["--skip-plots"]
    if backtest_only:
        options.append("--backtest-only")
    print("[1/3] Training the 1h price model", flush=True)
    command("train.py", "--run-name", PRICE_1H, "--forecast-lead-hours", "1", *options)
    print("[2/3] Training the 0.5h price model", flush=True)
    command("train.py", "--run-name", PRICE_05H, "--forecast-lead-hours", "0.5", *options)
    print("[3/3] Training the 1h capacity-margin model", flush=True)
    command("margin_expert.py", "--run-name", MARGIN_1H, "--base-run", PRICE_1H,
            "--forecast-lead-hours", "1", *options)


def load_forecast(run, filename):
    import pandas as pd

    frame = pd.read_csv(OUTPUTS / run / filename)
    frame["period_sgt"] = pd.to_datetime(frame["period_sgt"], utc=True).dt.tz_convert("Asia/Singapore")
    return frame.set_index("period_sgt", verify_integrity=True)


def export_best():
    import numpy as np
    import pandas as pd
    from dataset_preprocessing import PRICE_COLUMNS

    filename = "november_predictions.csv"
    missing = [str(OUTPUTS / run / filename) for run in (MARGIN_1H, PRICE_05H)
               if not (OUTPUTS / run / filename).is_file()]
    if missing:
        raise SystemExit("Missing saved November forecasts:\n  " + "\n  ".join(missing)
                         + "\nRun run_forecast.py without --export-only to generate them.")

    november = load_forecast(MARGIN_1H, filename)
    latest = load_forecast(PRICE_05H, filename)
    expected = pd.date_range("2026-11-01", "2026-12-01", freq="30min",
                             inclusive="left", tz="Asia/Singapore")
    if not november.index.equals(expected) or not latest.index.equals(expected):
        raise ValueError("Both forecast runs must cover the same 1,440 November periods")
    energy = PRICE_COLUMNS[0]
    november[energy] = november[energy].where(november["margin_expert_activated"], latest[energy])
    if not np.isfinite(november[list(PRICE_COLUMNS)].to_numpy()).all():
        raise ValueError("November contains non-finite prices")
    OUT.mkdir(parents=True, exist_ok=True)
    november.loc[:, list(PRICE_COLUMNS)].to_csv(OUT / filename)
    november.to_csv(OUT / "november_diagnostics.csv")
    print(f"Saved {len(november):,} periods and four prices to {OUT / filename}", flush=True)


def combine_backtest(out):
    import numpy as np
    import pandas as pd
    from dataset_preprocessing import PRICE_COLUMNS

    energy = PRICE_COLUMNS[0]
    previous = load_forecast(MARGIN_1H, "test_predictions.csv")
    latest = load_forecast(PRICE_05H, "test_predictions.csv")
    if not previous.index.equals(latest.index):
        raise ValueError("October 1h and 0.5h periods do not align")
    comparison = previous.copy()
    for market in PRICE_COLUMNS:
        comparison[f"baseline_{market}"] = previous[f"predicted_{market}"]
        if not np.allclose(previous[f"actual_{market}"], latest[f"actual_{market}"], atol=0.001, rtol=0):
            raise ValueError(f"October target labels differ for {market}")
    comparison[f"predicted_{energy}"] = previous[f"predicted_{energy}"].where(
        previous["margin_expert_activated"], latest[f"predicted_{energy}"]
    )
    comparison.to_csv(out / "test_predictions.csv")

    thresholds = pd.read_csv(OUTPUTS / MARGIN_1H / "metrics.csv").query(
        "split == 'test' and method == 'TCN_plus_margin'"
    ).set_index("market")["train_p99_threshold"]
    rows = []
    for market in PRICE_COLUMNS:
        actual = comparison[f"actual_{market}"]
        spike = actual >= thresholds[market]
        for method, prefix in (("1h two-stage", "baseline"), ("Combined", "predicted")):
            error = comparison[f"{prefix}_{market}"] - actual
            rows.append({"split": "test", "method": method, "market": market, "n": len(actual),
                         "mae_sgd_mwh": error.abs().mean(),
                         "rmse_sgd_mwh": np.sqrt(error.pow(2).mean()),
                         "train_p99_threshold": thresholds[market], "spike_n": int(spike.sum()),
                         "spike_mae_sgd_mwh": error[spike].abs().mean()})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "metrics.csv", index=False)
    print(metrics[["market", "method", "mae_sgd_mwh", "spike_mae_sgd_mwh"]].to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="Train from scratch and export (the default)")
    mode.add_argument("--backtest-only", action="store_true", help="Train from scratch for the October comparison only")
    mode.add_argument("--export-only", action="store_true", help="Use previously saved November forecasts")
    parser.add_argument("--three-model", action="store_true", help="Run the previous three-model comparison pipeline")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Select the shared TCN training device")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()
    if args.three_model and args.device != "auto":
        parser.error("--device applies to the shared TCN")
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix and ".venv" in Path(sys.executable).parts:
        conda_python = Path(conda_prefix) / "python.exe"
        if conda_python.is_file():
            raise SystemExit(subprocess.call([str(conda_python), __file__, *sys.argv[1:]]))

    if not args.three_model:
        if args.export_only:
            forecast = SHARED_OUT / "november_predictions.csv"
            if not forecast.is_file():
                raise SystemExit("Shared TCN forecast is missing. Run without --export-only to generate it.")
            print(f"Saved forecast: {forecast}", flush=True)
            return
        options = ["--backtest-only"] if args.backtest_only else []
        if args.device != "auto":
            options.extend(["--device", args.device])
        command("shared_train.py", *options)
        if not args.skip_plots:
            settings = json.loads((SHARED_OUT / "settings.json").read_text(encoding="utf-8"))
            labels = "shared" if settings["reference_available"] else "shared-raw"
            command("plot_results.py", str(SHARED_OUT), "margin_expert", labels)
        print(f"Results: {SHARED_OUT}", flush=True)
        return

    if args.export_only:
        export_best()
        return

    train_best_pipeline(args.backtest_only)
    if not args.backtest_only:
        export_best()
    OUT.mkdir(parents=True, exist_ok=True)
    combine_backtest(OUT)
    if not args.skip_plots:
        print("Rendering overall, weekly and daily October waveforms", flush=True)
        command("plot_results.py", str(OUT), "margin_expert", "combined")
    print(f"Results: {OUT}", flush=True)


if __name__ == "__main__":
    main()
