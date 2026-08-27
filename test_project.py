import pandas as pd

from solarsight.features import FEATURE_COLUMNS, build_features
from solarsight.generate_data import create_dataset
from solarsight.train import train_model


def test_feature_builder_returns_expected_columns():
    data = create_dataset(40)
    features = build_features(data)
    assert list(features.columns) == FEATURE_COLUMNS
    assert not features.isna().any().any()


def test_training_produces_usable_model():
    model, metrics = train_model(create_dataset(80))
    predictions = model.predict(build_features(create_dataset(30).head(3)))
    assert len(predictions) == 3
    assert metrics["mae_kwh"] >= 0
    assert "best_params" in metrics
