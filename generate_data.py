"""Create a realistic synthetic daily solar and weather dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def create_dataset(days: int, seed: int = 42, system_kw: float = 5.0) -> pd.DataFrame:
    """Generate daily weather observations and energy output for a small PV system."""
    if days < 30:
        raise ValueError("Use at least 30 days to capture meaningful weather variation.")
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", periods=days, freq="D")
    doy = dates.dayofyear.to_numpy()
    seasonal_sun = 4.7 + 1.8 * np.sin(2 * np.pi * (doy - 80) / 365)
    irradiance = np.clip(seasonal_sun + rng.normal(0, 0.65, days), 0.4, None)
    cloud_cover = np.clip(rng.beta(2.2, 2.5, days) * 100, 0, 100)
    temperature = 25 + 8 * np.sin(2 * np.pi * (doy - 110) / 365) + rng.normal(0, 3, days)
    humidity = np.clip(72 - 0.75 * (temperature - 20) + rng.normal(0, 9, days), 20, 100)
    wind = np.clip(rng.gamma(2, 1.2, days), 0, 16)
    rain = np.where(cloud_cover > 65, rng.gamma(1.5, 2, days), 0)

    effective_irradiance = irradiance * (1 - 0.72 * cloud_cover / 100)
    temperature_factor = 1 - 0.004 * np.maximum(temperature - 25, 0)
    weather_loss = 1 - 0.012 * np.minimum(rain, 8)
    output = np.clip(system_kw * effective_irradiance * 0.83 * temperature_factor * weather_loss + rng.normal(0, 0.45, days), 0, None)

    return pd.DataFrame({
        "date": dates.strftime("%Y-%m-%d"),
        "irradiance_kwh_m2": irradiance.round(2),
        "cloud_cover_pct": cloud_cover.round(1),
        "temperature_c": temperature.round(1),
        "humidity_pct": humidity.round(1),
        "wind_speed_mps": wind.round(2),
        "precipitation_mm": rain.round(2),
        "energy_output_kwh": output.round(2),
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic solar weather data.")
    parser.add_argument("--output", default="data/solar_weather.csv")
    parser.add_argument("--days", type=int, default=1095)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--system-kw", type=float, default=5.0)
    args = parser.parse_args()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    create_dataset(args.days, args.seed, args.system_kw).to_csv(output, index=False)
    print(f"Created {args.days} daily records at {output}")


if __name__ == "__main__":
    main()
