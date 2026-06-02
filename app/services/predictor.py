from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pandas as pd

from app.core.exceptions import PredictionError
from app.models.schemas import HousingFeatures, MetricsResponse, ModelInfoResponse

if TYPE_CHECKING:
    from app.model_loader import ModelArtifact


class PredictorService:
    def __init__(self, artifact: ModelArtifact, metrics: dict[str, float]) -> None:
        self._model = artifact.model
        self._feature_order = artifact.feature_order
        self._metadata = artifact.metadata
        self._metrics = metrics

    def predict_one(self, payload: HousingFeatures) -> int:
        return self.predict_batch([payload])[0]

    def predict_batch(self, payloads: list[HousingFeatures]) -> list[int]:
        try:
            frame = pd.DataFrame(
                [payload.model_dump() for payload in payloads],
                columns=self._feature_order,
            )
            predictions = self._model.predict(frame)
        except Exception as exc:
            raise PredictionError("Unable to generate prediction") from exc

        return [int(round(max(float(value), 0.0))) for value in predictions]

    def model_info(self) -> ModelInfoResponse:
        estimator = self._linear_regression_estimator()
        coefficients = getattr(estimator, "coef_", [])
        intercept = getattr(estimator, "intercept_", 0.0)

        return ModelInfoResponse(
            model=str(self._metadata.get("algorithm", "LinearRegression")),
            coefficients={
                feature: float(coefficient)
                for feature, coefficient in zip(self._feature_order, coefficients, strict=False)
            },
            intercept=float(intercept),
            metrics=MetricsResponse(**self._metrics),
        )

    def _linear_regression_estimator(self) -> Any:
        named_steps = getattr(self._model, "named_steps", None)
        if isinstance(named_steps, dict) and "regressor" in named_steps:
            return named_steps["regressor"]
        return self._model
