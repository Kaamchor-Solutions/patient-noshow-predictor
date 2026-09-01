"""Smoke tests for the training pipeline."""

from pathlib import Path

import joblib

from noshow.train import train_pipeline


def test_quick_pipeline_writes_artifacts(tmp_path):
    metrics = train_pipeline(artifact_dir=tmp_path, data_dir=tmp_path / "data", quick=True)

    assert (tmp_path / "model.joblib").exists()
    assert (tmp_path / "metrics.json").exists()
    assert (tmp_path / "data" / "appointments.csv").exists()

    assert metrics["best_model"] in metrics["models"]
    best = metrics["models"][metrics["best_model"]]
    assert best["roc_auc"] > 0.5  # better than random on synthetic signal

    bundle = joblib.load(tmp_path / "model.joblib")
    assert bundle["name"] == metrics["best_model"]
    assert bundle["features"]
    assert "no_show" not in bundle["features"]


def test_fairness_report_present(tmp_path):
    metrics = train_pipeline(artifact_dir=tmp_path, data_dir=tmp_path / "data", quick=True)
    assert "fairness" in metrics
    for section in ("insurance", "age_band"):
        assert "groups" in metrics["fairness"][section]
    assert "calibration" in metrics
