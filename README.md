# SolarSight: Solar Panel Output Predictor

SolarSight predicts a solar panel system's **daily energy generation (kWh)** from weather data. It is a compact end-to-end machine-learning project designed for a portfolio or college application: it creates realistic demo data, engineers solar-relevant features, trains a regression model, evaluates it, and makes predictions from a CSV file.

## What it demonstrates

- Data generation and reproducible experiments
- Weather-aware feature engineering (irradiance, cloud cover, temperature, wind)
- Model selection with cross-validation
- Model persistence and a command-line prediction workflow
- Automated tests and clean project structure

## Project structure

```
solarsight/
├── data/                 # Generated data (created when you run the project)
├── models/               # Saved trained model (created when training)
├── src/solarsight/       # Application code
├── tests/                # Automated tests
├── requirements.txt
└── README.md
```

## Quick start

Requires Python 3.10+.

```bash
git clone https://github.com/YOUR-USERNAME/solarsight.git
cd solarsight
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### 1. Generate a demo weather dataset

```bash
python -m solarsight.generate_data --output data/solar_weather.csv --days 1095
```

### 2. Train and evaluate the model

```bash
python -m solarsight.train --data data/solar_weather.csv --model-out models/solar_model.joblib
```

The command reports MAE, RMSE, R², and the best cross-validation parameters. It also saves a reusable model.

### 3. Predict output for new weather records

```bash
python -m solarsight.predict --model models/solar_model.joblib --input data/solar_weather.csv --output data/predictions.csv
```

The input CSV needs these weather columns:

`date, irradiance_kwh_m2, cloud_cover_pct, temperature_c, humidity_pct, wind_speed_mps, precipitation_mm`

## Model approach

The model is a `RandomForestRegressor` inside a scikit-learn pipeline. The pipeline derives:

- Month and day-of-year (seasonality)
- A cloud-adjusted irradiance estimate
- Temperature deviation from the nominal panel operating temperature

Random forests are a suitable baseline here because solar output has nonlinear relationships with irradiance and cloud cover. In a real deployment, replace the synthetic data with measurements from an inverter or monitoring platform and retrain regularly.

## Run tests

```bash
pytest -q
```

## Ideas to extend it

- Add a Streamlit dashboard with weather inputs and an output chart.
- Connect to an API such as Open-Meteo for live weather forecasts.
- Use hourly data and add sun position/location features.
- Compare gradient boosting and time-series models.

## Portfolio note

For your application, explain the project in your own words and include a screenshot of the training metrics. Be transparent that the included dataset is synthetic and that the architecture is intended to transfer to real solar-monitoring data.

## License

MIT License — see [LICENSE](LICENSE).
