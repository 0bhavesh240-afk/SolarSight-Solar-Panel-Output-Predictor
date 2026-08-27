"""Train and evaluate a solar-output regression model."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

from solarsight.features import build_features


def train_model(frame: pd.DataFrame) -> tuple[Pipeline, dict[str, float | dict[str, int]]]:
    """Fit a tuned model and return it with held-out evaluation metrics."""
    if "energy_output_kwh" not in frame:
        raise ValueError("Training data needs an 'energy_output_kwh' target column.")
    x_train, x_test, y_train, y_test = train_test_split(
        build_features(frame), frame["energy_output_kwh"], test_size=0.2, random_state=42
    )
    # A single worker keeps runs reliable on small laptops and restricted environments.
    pipeline = Pipeline([("model", RandomForestRegressor(random_state=42, n_jobs=1))])
    search = GridSearchCV(
        pipeline,
        {"model__n_estimators": [150, 250], "model__max_depth": [8, None], "model__min_samples_leaf": [1, 2]},
        cv=4,
        scoring="neg_mean_absolute_error",
        n_jobs=1,
    )
    search.fit(x_train, y_train)
    predicted = search.predict(x_test)
    metrics = {
        "mae_kwh": round(mean_absolute_error(y_test, predicted), 3),
        "rmse_kwh": round(mean_squared_error(y_test, predicted) ** 0.5, 3),
        "r2": round(r2_score(y_test, predicted), 3),
        "best_params": search.best_params_,
    }
    return search.best_estimator_, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SolarSight.")
    parser.add_argument("--data", default="data/solar_weather.csv")
    parser.add_argument("--model-out", default="models/solar_model.joblib")
    args = parser.parse_args()
    frame = pd.read_csv(args.data)
    model, metrics = train_model(frame)
    path = Path(args.model_out)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    print("Training complete")
    print(f"MAE: {metrics['mae_kwh']} kWh | RMSE: {metrics['rmse_kwh']} kWh | R²: {metrics['r2']}")
    print(f"Best parameters: {metrics['best_params']}")
    print(f"Saved model to {path}")


if __name__ == "__main__":
    main()
