"""Tests for the feature assembly."""

from noshow.data_generator import generate_appointments
from noshow.features import build_features


def test_features_are_numeric_and_clean():
    df = generate_appointments(n_patients=40, days=20, seed=5)
    X = build_features(df)
    assert len(X) == len(df)
    assert all(str(dtype) == "float64" for dtype in X.dtypes)
    assert not X.isna().any().any()


def test_label_never_leaks_into_features():
    df = generate_appointments(n_patients=40, days=20, seed=5)
    X = build_features(df)
    forbidden = {"no_show", "appointment_id", "patient_id", "booked_at", "scheduled_for"}
    assert not forbidden & set(X.columns)


def test_one_hot_columns_are_prefixed():
    df = generate_appointments(n_patients=40, days=20, seed=5)
    X = build_features(df)
    assert any(c.startswith("insurance_") for c in X.columns)
    assert any(c.startswith("weekday_") for c in X.columns)
