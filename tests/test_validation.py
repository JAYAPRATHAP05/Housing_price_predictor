from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.api.routes import get_predictor
from app.core.exceptions import ModelNotFoundError
from app.main import app
from tests.test_predict import FakePredictor, valid_payload


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_predictor] = lambda: FakePredictor()
    yield TestClient(app)
    app.dependency_overrides.clear()


def test_invalid_payload_returns_validation_detail(client: TestClient) -> None:
    payload = valid_payload()
    payload["square_feet"] = 0

    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    body = response.json()
    assert "detail" in body
    assert isinstance(body["detail"], list)


def test_empty_batch_returns_validation_detail(client: TestClient) -> None:
    response = client.post("/predict/batch", json=[])

    assert response.status_code == 422
    assert isinstance(response.json()["detail"], list)


def test_missing_model_returns_service_unavailable() -> None:
    app.dependency_overrides[get_predictor] = lambda: (_ for _ in ()).throw(
        ModelNotFoundError("Model artifact not found at models/model.pkl")
    )
    client = TestClient(app)

    response = client.post("/predict", json=valid_payload())

    app.dependency_overrides.clear()
    assert response.status_code == 503
    assert response.json() == {"detail": "Model artifact not found at models/model.pkl"}
