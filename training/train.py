from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

FEATURE_COLUMNS: Final[list[str]] = [
    "square_feet",
    "bedroom",
    "bathroom",
    "year_built",
    "lot_size",
    "distance_to_city_center",
    "school_rating",
]
TARGET_COLUMN: Final[str] = "price"
ID_COLUMN: Final[str] = "id"
REQUIRED_COLUMNS: Final[list[str]] = [ID_COLUMN, *FEATURE_COLUMNS, TARGET_COLUMN]
COLUMN_ALIASES: Final[dict[str, tuple[str, ...]]] = {
    "square_feet": ("square_footage", "sqft"),
    "bedroom": ("bedrooms",),
    "bathroom": ("bathrooms",),
}

logger = logging.getLogger(__name__)


class DatasetValidationError(Exception):
    pass


class TrainingError(Exception):
    pass


@dataclass(frozen=True)
class TrainingConfig:
    data_path: Path
    model_dir: Path
    test_size: float = 0.2
    random_state: int = 42


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )


def load_dataset(path: Path) -> pd.DataFrame:
    try:
        dataset = pd.read_csv(path)
    except Exception as exc:
        raise TrainingError(f"Unable to read dataset at {path}") from exc

    normalized_dataset = normalize_columns(dataset)
    validate_dataset_schema(normalized_dataset)
    return clean_dataset(normalized_dataset)


def normalize_columns(dataset: pd.DataFrame) -> pd.DataFrame:
    rename_map: dict[str, str] = {}
    for canonical_column, aliases in COLUMN_ALIASES.items():
        if canonical_column in dataset.columns:
            continue
        matching_alias = next((alias for alias in aliases if alias in dataset.columns), None)
        if matching_alias is not None:
            rename_map[matching_alias] = canonical_column

    if rename_map:
        logger.info("normalizing dataset columns: %s", rename_map)
    return dataset.rename(columns=rename_map)


def validate_dataset_schema(dataset: pd.DataFrame) -> None:
    if dataset.empty:
        raise DatasetValidationError("Dataset is empty")
    if dataset.columns.duplicated().any():
        raise DatasetValidationError("Dataset contains duplicate columns")

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in dataset.columns]
    if missing_columns:
        raise DatasetValidationError(f"Dataset is missing columns: {', '.join(missing_columns)}")


def clean_dataset(dataset: pd.DataFrame) -> pd.DataFrame:
    cleaned = dataset[REQUIRED_COLUMNS].drop(columns=[ID_COLUMN]).copy()
    for column in [*FEATURE_COLUMNS, TARGET_COLUMN]:
        cleaned[column] = coerce_numeric_column(cleaned[column], column)

    if cleaned[TARGET_COLUMN].isna().any():
        raise DatasetValidationError("Target column contains missing values")

    validate_business_rules(cleaned)

    if len(cleaned) < 5:
        raise DatasetValidationError("Dataset must contain at least 5 rows")

    return cleaned


def coerce_numeric_column(series: pd.Series, column: str) -> pd.Series:
    converted = pd.to_numeric(series, errors="coerce")
    malformed_mask = series.notna() & converted.isna()
    if malformed_mask.any():
        raise DatasetValidationError(f"Column '{column}' contains non-numeric values")
    return converted


def validate_business_rules(dataset: pd.DataFrame) -> None:
    current_year = date.today().year
    rules = {
        "square_feet": dataset["square_feet"].dropna() > 0,
        "bedroom": dataset["bedroom"].dropna() > 0,
        "bathroom": dataset["bathroom"].dropna() > 0,
        "year_built": dataset["year_built"].dropna().between(1800, current_year),
        "lot_size": dataset["lot_size"].dropna() > 0,
        "distance_to_city_center": dataset["distance_to_city_center"].dropna() >= 0,
        "school_rating": dataset["school_rating"].dropna().between(0, 10),
        "price": dataset["price"].dropna() > 0,
    }
    invalid_columns = [column for column, valid_mask in rules.items() if not valid_mask.all()]
    if invalid_columns:
        raise DatasetValidationError(
            f"Dataset contains invalid values in: {', '.join(invalid_columns)}"
        )


def train_model(dataset: pd.DataFrame, config: TrainingConfig) -> tuple[Pipeline, dict[str, float]]:
    features = dataset[FEATURE_COLUMNS]
    target = dataset[TARGET_COLUMN]

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=config.test_size,
        random_state=config.random_state,
    )

    pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("regressor", LinearRegression()),
        ]
    )
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "r2": float(r2_score(y_test, predictions)),
    }
    return pipeline, metrics


def persist_artifacts(
    model: Pipeline,
    metrics: dict[str, float],
    dataset_rows: int,
    config: TrainingConfig,
) -> None:
    config.model_dir.mkdir(parents=True, exist_ok=True)
    artifact = {
        "model": model,
        "feature_order": FEATURE_COLUMNS,
        "metadata": {
            "algorithm": "LinearRegression",
            "trained_at": datetime.now(tz=UTC).isoformat(),
            "dataset_path": str(config.data_path),
            "dataset_rows": dataset_rows,
            "test_size": config.test_size,
            "random_state": config.random_state,
            "column_aliases": COLUMN_ALIASES,
            "metrics": metrics,
        },
    }

    model_path = config.model_dir / "model.pkl"
    metrics_path = config.model_dir / "metrics.json"
    joblib.dump(artifact, model_path)
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    logger.info("persisted model artifact to %s", model_path)
    logger.info("persisted metrics artifact to %s", metrics_path)


def run_training(config: TrainingConfig) -> None:
    logger.info("loading dataset from %s", config.data_path)
    dataset = load_dataset(config.data_path)
    model, metrics = train_model(dataset, config)
    persist_artifacts(model, metrics, len(dataset), config)
    logger.info("training completed with metrics: %s", metrics)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the housing price model.")
    parser.add_argument("--data", type=Path, default=Path("data/housing.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    return parser.parse_args()


def main() -> int:
    configure_logging()
    args = parse_args()
    config = TrainingConfig(
        data_path=args.data,
        model_dir=args.model_dir,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    try:
        run_training(config)
    except (DatasetValidationError, TrainingError) as exc:
        logger.error("training failed: %s", exc)
        return 1
    except Exception:
        logger.exception("training failed unexpectedly")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
