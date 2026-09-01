"""Tests for the synthetic appointment generator."""

import pandas as pd

from noshow.config import CLINIC_WEEKDAYS
from noshow.data_generator import COLUMNS, generate_appointments


def test_columns_and_labels():
    df = generate_appointments(n_patients=30, days=20, seed=1)
    assert list(df.columns) == COLUMNS
    assert set(df["no_show"].unique()) == {0, 1}
    assert df["no_show"].mean() > 0


def test_no_show_rate_is_realistic():
    df = generate_appointments(n_patients=200, days=45, seed=42)
    assert 0.08 < df["no_show"].mean() < 0.35


def test_clinic_never_schedules_sundays():
    df = generate_appointments(n_patients=120, days=60, seed=5)
    assert set(df["weekday"].unique()) <= set(CLINIC_WEEKDAYS)


def test_lead_time_consistency():
    df = generate_appointments(n_patients=60, days=30, seed=9)
    delta = (df["scheduled_for"].dt.normalize() - df["booked_at"].dt.normalize()).dt.days
    assert (delta >= 0).all()
    assert (df["lead_days"] == delta).all()


def test_generator_is_reproducible():
    a = generate_appointments(n_patients=15, days=10, seed=99)
    b = generate_appointments(n_patients=15, days=10, seed=99)
    pd.testing.assert_frame_equal(a, b)


def test_invalid_arguments_raise():
    import pytest

    with pytest.raises(ValueError):
        generate_appointments(n_patients=1)
