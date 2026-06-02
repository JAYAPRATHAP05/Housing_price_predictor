from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Body, Depends

from app.core.config import get_settings
from app.model_loader import get_predictor
from app.models.schemas import (
    BatchPredictionResponse,
    HealthResponse,
    HousingFeatures,
    ModelInfoResponse,
    PredictionResponse,
)
from app.services.predictor import PredictorService

router = APIRouter()
settings = get_settings()


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["system"],
)
def health() -> HealthResponse:
    return HealthResponse(status="healthy")


@router.get(
    "/model-info",
    response_model=ModelInfoResponse,
    summary="Current model metadata",
    tags=["model"],
)
def model_info(
    predictor: Annotated[PredictorService, Depends(get_predictor)],
) -> ModelInfoResponse:
    return predictor.model_info()


@router.post(
    "/predict",
    response_model=PredictionResponse,
    summary="Predict a single housing price",
    tags=["prediction"],
)
def predict(
    payload: HousingFeatures,
    predictor: Annotated[PredictorService, Depends(get_predictor)],
) -> PredictionResponse:
    return PredictionResponse(predicted_price=predictor.predict_one(payload))


@router.post(
    "/predict/batch",
    response_model=BatchPredictionResponse,
    summary="Predict multiple housing prices",
    tags=["prediction"],
)
def predict_batch(
    payload: Annotated[
        list[HousingFeatures],
        Body(
            min_length=1,
            max_length=settings.batch_prediction_limit,
            examples=[
                [
                    {
                        "square_feet": 1800,
                        "bedroom": 3,
                        "bathroom": 2,
                        "year_built": 2005,
                        "lot_size": 7000,
                        "distance_to_city_center": 4.5,
                        "school_rating": 8.2,
                    }
                ]
            ],
        ),
    ],
    predictor: Annotated[PredictorService, Depends(get_predictor)],
) -> BatchPredictionResponse:
    return BatchPredictionResponse(predictions=predictor.predict_batch(payload))
