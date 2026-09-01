"""Feature assembly for NoShow Radar.

NoShow prediction is made **at booking time**, so only information available
on the booking screen is used: appointment timing, patient profile and the
patient's *historical* no-show rate. Nothing computed after the appointment
ever leaks into the features.

Usage::

    from noshow.data_generator import generate_appointments
    from noshow.features import build_features

    X = build_features(generate_appointments())
"""

from __future__ import annotations

import pandas as pd

from .config import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return the one-hot encoded model matrix for the given appointments.

    Column order/identity must match ``bundle['features']`` saved by the
    trainer; the serving layer reindexes with ``fill_value=0`` so that unseen
    category combinations never crash the API.
    """
    return pd.get_dummies(
        df[NUMERIC_FEATURES + CATEGORICAL_FEATURES],
        columns=CATEGORICAL_FEATURES,
        dtype=float,
    ).astype("float64")
