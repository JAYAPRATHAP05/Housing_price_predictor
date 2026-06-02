from __future__ import annotations

from pathlib import Path

import joblib
import pytest

from app.core.exceptions import ModelLoadError, ModelNotFoundError
from app.model_loader import clear_model_cache, load_metrics, load_model_artifact
from app.models.schemas import HousingFeatures
from app.services.predictor import PredictorService
from tests.test_predict import valid_payload


def test_real_predictor_uses_trained_model() -> None:
    artifact = load_model_artifact(Path("models/model.pkl"))
    metrics = load_metrics(Path("models/metrics.json"))
    predictor = PredictorService(artifact=artifact, metrics=metrics)

    prediction = predictor.predict_one(HousingFeatures(**valid_payload()))
    info = predictor.model_info()

    assert prediction > 0
    assert info.model == "LinearRegression"
    assert set(info.coefficients) == set(artifact.feature_order)
    assert info.metrics.r2 > 0


def test_load_metrics_defaults_when_file_missing(tmp_path: Path) -> None:
    metrics = load_metrics(tmp_path / "missing.json")

    assert metrics == {"mae": 0.0, "rmse": 0.0, "r2": 0.0}


def test_load_model_artifact_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ModelNotFoundError):
        load_model_artifact(tmp_path / "missing.pkl")


def test_load_model_artifact_rejects_malformed_artifact(tmp_path: Path) -> None:
    artifact_path = tmp_path / "bad.pkl"
    joblib.dump({"feature_order": ["square_feet"]}, artifact_path)

    with pytest.raises(ModelLoadError):
        load_model_artifact(artifact_path)


def test_load_metrics_rejects_malformed_metrics(tmp_path: Path) -> None:
    metrics_path = tmp_path / "bad_metrics.json"
    metrics_path.write_text("{}", encoding="utf-8")

    with pytest.raises(ModelLoadError):
        load_metrics(metrics_path)


def test_clear_model_cache() -> None:
    clear_model_cache()
