"""Regenerate the November handoff from a trained artifact and forecast inputs."""

import argparse
from pathlib import Path

import joblib
import pandas as pd
from threadpoolctl import threadpool_limits

from data import SOURCE_FILES, load_forecasts
from features import add_offers, forecast_features
from train import ROOT, predict, prediction_frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT)
    args = parser.parse_args()
    artifact = joblib.load(args.model)
    lead = artifact["lead_hours"]
    context = load_forecasts(args.data_root / SOURCE_FILES["train_x"], lead, "2026-07-01", "2026-11-01")
    november = load_forecasts(args.data_root / SOURCE_FILES["test_x"], lead, "2026-11-01", "2026-12-01")
    features = forecast_features(pd.concat([context, november], ignore_index=True))
    if artifact["uses_offers"]:
        features, _, _ = add_offers(features, args.data_root)
    features = features.loc[features.index >= "2026-11-01"]
    with threadpool_limits(limits=2):
        point, risk = predict(artifact, features)
    prediction_frame(features, point, risk).assign(model_version=artifact["name"]).to_csv(args.output, mode="x")


if __name__ == "__main__":
    main()
