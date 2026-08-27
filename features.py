"""Feature engineering shared by model training and inference."""

from __future__ import annotations

import pandas as pd

WEATHER_COLUMNS = [
    "irradiance_kwh_m2",
    "cloud_cover_pct",
    "temperature_c",
    "humidity_pct",
    "wind_speed_mps",
    "precipitation_mm",
]
FEATURE_COLUMNS = WEATHER_COLUMNS + ["month", "day_of_year", "effective_irradiance", "temp_deviation_c"]


def build_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate raw weather data and return model-ready numerical features."""
    missing = set(["date", *WEATHER_COLUMNS]).difference(frame.columns)
    if missing:
        raise ValueError(f"Input data is missing required columns: {sorted(missing)}")

    result = frame.copy()
    dates = pd.to_datetime(result["date"], errors="raise")
    result["month"] = dates.dt.month
    result["day_of_year"] = dates.dt.dayofyear
    result["effective_irradiance"] = result["irradiance_kwh_m2"] * (1 - result["cloud_cover_pct"] / 100)
    # Crystalline silicon panels become less efficient when much hotter than 25°C.
    result["temp_deviation_c"] = (result["temperature_c"] - 25).abs()
    return result[FEATURE_COLUMNS]
