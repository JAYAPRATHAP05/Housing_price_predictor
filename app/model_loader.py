from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib

from app.core.config import get_settings
from app.core.exceptions import ModelLoadError, ModelNotFoundError
from app.services.predictor import PredictorService


@dataclass(frozen=True)
class ModelArtifact:
    model: Any
    feature_order: tuple[str, ...]
    metadata: dict[str, Any]


def load_model_artifact(model_path: Path) -> ModelArtifact:
    if not model_path.exists():
        raise ModelNotFoundError(f"Model artifact not found at {model_path}")

    try:
        raw_artifact = joblib.load(model_path)
    except Exception as exc:
        raise ModelLoadError(f"Unable to load model artifact at {model_path}") from exc

    if not isinstance(raw_artifact, dict):
        raise ModelLoadError("Model artifact must be a dictionary")

    model = raw_artifact.get("model")
    feature_order = raw_artifact.get("feature_order")
    metadata = raw_artifact.get("metadata", {})

    if model is None:
        raise ModelLoadError("Model artifact is missing 'model'")
    if not isinstance(feature_order, list | tuple) or not all(
        isinstance(feature, str) for feature in feature_order
    ):
        raise ModelLoadError("Model artifact has invalid 'feature_order'")
    if not isinstance(metadata, dict):
        raise ModelLoadError("Model artifact has invalid 'metadata'")

    return ModelArtifact(
        model=model,
        feature_order=tuple(feature_order),
        metadata=metadata,
    )


def load_metrics(metrics_path: Path) -> dict[str, float]:
    if not metrics_path.exists():
        return {"mae": 0.0, "rmse": 0.0, "r2": 0.0}

    try:
        with metrics_path.open("r", encoding="utf-8") as file:
            metrics = json.load(file)
    except Exception as exc:
        raise ModelLoadError(f"Unable to load metrics at {metrics_path}") from exc

    required_metrics = ("mae", "rmse", "r2")
    if not isinstance(metrics, dict) or any(metric not in metrics for metric in required_metrics):
        raise ModelLoadError("Metrics artifact is malformed")

    return {metric: float(metrics[metric]) for metric in required_metrics}


@lru_cache
def _cached_predictor(model_path: str, metrics_path: str) -> PredictorService:
    artifact = load_model_artifact(Path(model_path))
    metrics = load_metrics(Path(metrics_path))
    return PredictorService(artifact=artifact, metrics=metrics)


def get_predictor() -> PredictorService:
    settings = get_settings()
    return _cached_predictor(
        str(settings.model_path),
        str(settings.metrics_path),
    )


def clear_model_cache() -> None:
    _cached_predictor.cache_clear()
