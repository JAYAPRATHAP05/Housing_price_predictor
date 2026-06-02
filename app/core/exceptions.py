from __future__ import annotations


class HousingApiError(Exception):
    status_code = 500

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class ModelNotFoundError(HousingApiError):
    status_code = 503


class ModelLoadError(HousingApiError):
    status_code = 503


class PredictionError(HousingApiError):
    status_code = 500
