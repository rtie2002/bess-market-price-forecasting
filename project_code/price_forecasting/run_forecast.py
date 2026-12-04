"""Train the shared four-market TCN from scratch and export its November forecast."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parent


def command(script, *args):
    subprocess.run([sys.executable, str(HERE / script), *args], cwd=HERE, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--train", action="store_true", help="Train from scratch and export (the default)")
    mode.add_argument("--backtest-only", action="store_true", help="Train from scratch for the October comparison only")
    mode.add_argument("--export-only", action="store_true", help="Use previously saved November forecasts")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                        help="Select the shared TCN training device")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix and ".venv" in Path(sys.executable).parts:
        conda_python = Path(conda_prefix) / "python.exe"
        if conda_python.is_file():
            raise SystemExit(subprocess.call([str(conda_python), __file__, *sys.argv[1:]]))

    import yaml

    config = yaml.safe_load((HERE / "config.yaml").read_text(encoding="utf-8"))
    experiment = config["experiment"]
    out = HERE / "outputs" / experiment["name"]
    if args.export_only:
        forecast = out / "november_predictions.csv"
        if not forecast.is_file():
            raise SystemExit("Shared TCN forecast is missing. Run without --export-only to generate it.")
        print(f"Saved forecast: {forecast}", flush=True)
        return

    options = ["--run-name", experiment["name"],
               "--calendar-fusion", experiment["calendar_fusion"],
               "--scarcity-threshold-mw", str(experiment["scarcity_threshold_mw"])]
    if args.backtest_only:
        options.append("--backtest-only")
    if args.device != "auto":
        options.extend(["--device", args.device])
    command("shared_train.py", *options)
    if not args.skip_plots:
        command("plot_results.py", str(out))
    print(f"Results: {out}", flush=True)


if __name__ == "__main__":
    main()
