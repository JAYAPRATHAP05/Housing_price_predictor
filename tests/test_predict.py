from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.routes import get_predictor
from app.main import app
from app.models.schemas import HousingFeatures, ModelInfoResponse


class FakePredictor:
    def predict_one(self, payload: HousingFeatures) -> int:
        assert payload.square_feet == 1800
        return 298765

    def predict_batch(self, payloads: list[HousingFeatures]) -> list[int]:
        return [298765 for _ in payloads]

    def model_info(self) -> ModelInfoResponse:
        return ModelInfoResponse(
            model="LinearRegression",
            coefficients={
                "square_feet": 145.2,
                "bedroom": 12000.0,
                "bathroom": 8500.0,
                "year_built": 900.0,
                "lot_size": 4.1,
                "distance_to_city_center": -15000.0,
                "school_rating": 22000.0,
            },
            intercept=-1800000.0,
            metrics={"mae": 1000.0, "rmse": 1200.0, "r2": 0.95},
        )


@pytest.fixture(autouse=True)
def override_predictor() -> Iterator[None]:
    app.dependency_overrides[get_predictor] = lambda: FakePredictor()
    yield
    app.dependency_overrides.clear()


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


def valid_payload() -> dict[str, float | int]:
    return {
        "square_feet": 1800,
        "bedroom": 3,
        "bathroom": 2,
        "year_built": 2005,
        "lot_size": 7000,
        "distance_to_city_center": 4.5,
        "school_rating": 8.2,
    }


def test_single_prediction(client: TestClient) -> None:
    response = client.post("/predict", json=valid_payload())

    assert response.status_code == 200
    assert response.json() == {"predicted_price": 298765}


def test_batch_prediction(client: TestClient) -> None:
    response = client.post("/predict/batch", json=[valid_payload(), valid_payload()])

    assert response.status_code == 200
    assert response.json() == {"predictions": [298765, 298765]}


def test_model_info(client: TestClient) -> None:
    response = client.get("/model-info")

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "LinearRegression"
    assert "square_feet" in body["coefficients"]
    assert body["metrics"] == {"mae": 1000.0, "rmse": 1200.0, "r2": 0.95}
