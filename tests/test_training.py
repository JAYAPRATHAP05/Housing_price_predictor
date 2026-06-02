from __future__ import annotations

import json
from pathlib import Path

import pytest

from training.train import DatasetValidationError, TrainingConfig, load_dataset, run_training


def test_training_pipeline_uses_existing_csv(tmp_path: Path) -> None:
    run_training(TrainingConfig(data_path=Path("data/housing.csv"), model_dir=tmp_path))

    assert (tmp_path / "model.pkl").exists()
    metrics = json.loads((tmp_path / "metrics.json").read_text(encoding="utf-8"))
    assert set(metrics) == {"mae", "rmse", "r2"}


def test_source_csv_aliases_are_normalized() -> None:
    dataset = load_dataset(Path("data/housing.csv"))

    assert "square_feet" in dataset.columns
    assert "bedroom" in dataset.columns
    assert "bathroom" in dataset.columns
    assert "id" not in dataset.columns


def test_malformed_dataset_is_rejected(tmp_path: Path) -> None:
    malformed_dataset = tmp_path / "malformed.csv"
    malformed_dataset.write_text("id,square_footage,price\n1,1000,200000\n", encoding="utf-8")

    with pytest.raises(DatasetValidationError):
        load_dataset(malformed_dataset)
