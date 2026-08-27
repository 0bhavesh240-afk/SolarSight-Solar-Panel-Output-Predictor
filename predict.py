"""Run saved SolarSight model against a weather CSV."""

from __future__ import annotations

import argparse

import joblib
import pandas as pd

from solarsight.features import build_features


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict solar energy output from weather data.")
    parser.add_argument("--model", default="models/solar_model.joblib")
    parser.add_argument("--input", required=True, help="Weather CSV; target column is optional.")
    parser.add_argument("--output", default="data/predictions.csv")
    args = parser.parse_args()
    weather = pd.read_csv(args.input)
    model = joblib.load(args.model)
    results = weather.copy()
    results["predicted_energy_output_kwh"] = model.predict(build_features(weather)).round(2)
    results.to_csv(args.output, index=False)
    print(f"Saved {len(results)} predictions to {args.output}")


if __name__ == "__main__":
    main()
