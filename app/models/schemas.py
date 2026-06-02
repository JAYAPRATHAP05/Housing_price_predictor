from __future__ import annotations

from datetime import date
from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class HousingFeatures(BaseModel):
    square_feet: float = Field(..., gt=0, examples=[1800])
    bedroom: int = Field(..., gt=0, examples=[3])
    bathroom: float = Field(..., gt=0, examples=[2])
    year_built: int = Field(..., ge=1800, examples=[2005])
    lot_size: float = Field(..., gt=0, examples=[7000])
    distance_to_city_center: float = Field(..., ge=0, examples=[4.5])
    school_rating: float = Field(..., ge=0, le=10, examples=[8.2])

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "square_feet": 1800,
                "bedroom": 3,
                "bathroom": 2,
                "year_built": 2005,
                "lot_size": 7000,
                "distance_to_city_center": 4.5,
                "school_rating": 8.2,
            }
        },
    )

    @model_validator(mode="after")
    def validate_year_built(self) -> Self:
        current_year = date.today().year
        if self.year_built > current_year:
            raise ValueError(f"year_built must be less than or equal to {current_year}")
        return self


class PredictionResponse(BaseModel):
    predicted_price: int = Field(..., examples=[298765])


class BatchPredictionResponse(BaseModel):
    predictions: list[int] = Field(..., examples=[[298765]])


class MetricsResponse(BaseModel):
    mae: float
    rmse: float
    r2: float


class ModelInfoResponse(BaseModel):
    model: str = Field(..., examples=["LinearRegression"])
    coefficients: dict[str, float]
    intercept: float
    metrics: MetricsResponse


class HealthResponse(BaseModel):
    status: str = Field(..., examples=["healthy"])
