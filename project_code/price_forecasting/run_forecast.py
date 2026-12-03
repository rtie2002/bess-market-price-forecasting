"""Export the selected four-market November forecast from saved model outputs."""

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


def command(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *args], cwd=HERE, check=True)


def read_settings(run, filename):
    path = OUTPUTS / run / filename
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def has_outputs(run, *names):
    return all((OUTPUTS / run / name).is_file() for name in names)


def prepare_price(run, lead, config, backtest_only):
    import yaml

    options = ["--run-name", run, "--forecast-lead-hours", str(lead), "--skip-plots"]
    saved = read_settings(run, "model_metadata.json")
    config_path = OUTPUTS / run / "config.yaml"
    saved_config = (yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}) if config_path.is_file() else {}
    cached = (saved.get("forecast_lead_hours") == lead
              and saved.get("validation_start", "").startswith(config["split"]["validation_start"])
              and saved.get("test_start", "").startswith(config["split"]["test_start"])
              and not saved.get("condition_current", False)
              and all(saved_config.get(key) == config[key] for key in ("model", "training", "split"))
              and saved_config.get("data", {}).get("history_window_steps") == config["data"]["history_window_steps"]
              and has_outputs(run, "best_model.pt", "loss_history.csv", "test_predictions.csv",
                              "valid_predictions.csv", "metrics.csv"))
    if not cached:
        print(f"Training {run} ({lead:g}h)", flush=True)
        command("train.py", *options, *(["--backtest-only"] if backtest_only else []))
        return True
    elif not backtest_only and not (
        has_outputs(run, "november_predictions.csv", "november_model.pt")
        and read_settings(run, "november_model_metadata.json").get("forecast_lead_hours") == lead
    ):
        print(f"Refitting {run} for November", flush=True)
        command("train.py", *options, "--refit-only")
    else:
        print(f"Reusing {run}", flush=True)
    return False


def prepare_margin(config, backtest_only, price_retrained):
    options = ["--run-name", MARGIN_1H, "--base-run", PRICE_1H,
               "--forecast-lead-hours", "1", "--skip-plots"]
    saved = read_settings(MARGIN_1H, "backtest_settings.json")
    price = read_settings(PRICE_1H, "model_metadata.json")
    retrain = (
        price_retrained
        or saved.get("validation_start") != config["split"]["validation_start"]
        or not saved.get("test_start", "").startswith(config["split"]["test_start"])
        or Path(saved.get("base_run", "").replace("\\", "/")).name != PRICE_1H
        or saved.get("input_columns") != price["input_columns"]
        or not has_outputs(MARGIN_1H, "test_predictions.csv", "metrics.csv")
    )
    if retrain:
        print("Training the 1h margin model", flush=True)
        command("margin_expert.py", *options, "--backtest-only")
    if not backtest_only and (retrain or not (
        has_outputs(MARGIN_1H, "november_predictions.csv", "margin_tcn_november.pt")
        and read_settings(MARGIN_1H, "november_settings.json").get("forecast_lead_hours") == 1.0
    )):
        print("Refitting the 1h margin model for November", flush=True)
        command("margin_expert.py", *options, "--refit-only")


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
               if not has_outputs(run, filename)]
    if missing:
        raise SystemExit("Missing saved November forecasts:\n  " + "\n  ".join(missing)
                         + "\nRun run_forecast.py --train once to generate them.")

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
    mode.add_argument("--train", action="store_true", help="Build missing models and forecasts before exporting")
    mode.add_argument("--backtest-only", action="store_true", help="Generate the October comparison only")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix and ".venv" in Path(sys.executable).parts:
        conda_python = Path(conda_prefix) / "python.exe"
        if conda_python.is_file():
            subprocess.run([str(conda_python), __file__, *sys.argv[1:]], check=True)
            return

    if not (args.train or args.backtest_only):
        export_best()
        return

    import yaml

    config = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    retrained_1h = prepare_price(PRICE_1H, 1.0, config, args.backtest_only)
    prepare_price(PRICE_05H, 0.5, config, args.backtest_only)
    prepare_margin(config, args.backtest_only, retrained_1h)
    if args.train:
        export_best()
        return
    OUT.mkdir(parents=True, exist_ok=True)
    combine_backtest(OUT)
    if not args.skip_plots:
        print("Rendering overall, weekly and daily October waveforms", flush=True)
        command("plot_results.py", str(OUT), "margin_expert", "combined")
    print(f"Results: {OUT}", flush=True)


if __name__ == "__main__":
    main()
