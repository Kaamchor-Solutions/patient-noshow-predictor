"""Synthetic clinic appointment generator with realistic no-show behaviour.

Simulates a outpatient clinic population and generates labelled appointments.
The no-show outcome is driven by factors that are well documented in the
healthcare operations literature:

* longer booking lead times -> higher no-show probability
* SMS/WhatsApp reminders -> lower no-show probability
* prior no-show history -> strong predictor of future no-shows
* younger patients and self-pay patients -> higher no-show probability
* long travel distance, Monday mornings and late afternoon slots -> higher

Because the data is fully synthetic and labelled, the pipeline can be shared,
forked and demoed publicly without exposing any patient information.

Usage::

    python -m noshow.data_generator --out data/appointments.csv
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from .config import CLINIC_HOURS, CLINIC_WEEKDAYS, INSURANCE_TYPES

COLUMNS = [
    "appointment_id",
    "patient_id",
    "booked_at",
    "scheduled_for",
    "lead_days",
    "weekday",
    "hour",
    "sms_reminders",
    "prior_noshow_rate",
    "prior_appointments",
    "age",
    "insurance",
    "distance_km",
    "reschedule_count",
    "chronic_condition",
    "no_show",
]

#: Fixed simulation start -- keeps every run reproducible alongside the seed.
SIMULATION_START = pd.Timestamp("2026-06-01", tz=None)


def generate_appointments(
    n_patients: int = 1200,
    days: int = 90,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a labelled synthetic appointment dataset.

    Parameters
    ----------
    n_patients:
        Number of simulated patients.
    days:
        Length of the scheduling window in days.
    seed:
        Random seed -- fully deterministic for a fixed seed.
    """
    if n_patients < 2:
        raise ValueError("n_patients must be at least 2")

    rng = np.random.default_rng(seed)

    # ---- patient population ------------------------------------------------
    age = np.clip(rng.normal(45, 18, size=n_patients), 18, 90).round().astype(int)
    insurance = rng.choice(INSURANCE_TYPES, size=n_patients, p=[0.55, 0.30, 0.15])
    distance_km = np.round(np.clip(rng.gamma(2.0, 4.0, size=n_patients) + 1, 1, 60), 1)
    reliability = rng.beta(3, 2, size=n_patients)
    prior_noshow_rate = np.clip(0.02 + (1 - reliability) * 0.75, 0.0, 0.90).round(3)
    prior_appointments = np.maximum(rng.poisson(6, size=n_patients), 1)
    chronic_condition = rng.binomial(
        1, np.clip(0.15 + 0.003 * age, 0, 1)
    )

    # ---- appointments -------------------------------------------------------
    n_appts = np.maximum(rng.poisson(4, size=n_patients), 0)
    frames: list[pd.DataFrame] = []
    for i in range(n_patients):
        n = int(n_appts[i])
        if n == 0:
            continue
        day_offset = rng.integers(0, days, size=n)
        hour = rng.choice(CLINIC_HOURS, size=n)
        # The clinic is closed on Sundays: push any Sunday slot to Monday.
        dates = pd.Series(SIMULATION_START + pd.to_timedelta(day_offset, unit="D"))
        dates = dates + pd.to_timedelta(
            (dates.dt.dayofweek == 6).astype(int), unit="D"
        )
        lead_days = np.clip(rng.exponential(11, size=n).round(), 0, 60).astype(int)
        booked_at = dates - pd.to_timedelta(lead_days, unit="D")

        frames.append(
            pd.DataFrame(
                {
                    "patient_id": f"PAT-{i:05d}",
                    "scheduled_for": dates + pd.to_timedelta(hour, unit="h"),
                    "booked_at": booked_at + pd.Timedelta(hours=12),
                    "lead_days": lead_days,
                    "hour": hour.astype(int),
                    "sms_reminders": rng.choice([0, 1, 2, 3], size=n, p=[0.25, 0.35, 0.30, 0.10]),
                    "prior_noshow_rate": np.full(n, prior_noshow_rate[i]),
                    "prior_appointments": np.full(n, prior_appointments[i]),
                    "age": np.full(n, age[i]),
                    "insurance": np.full(n, insurance[i]),
                    "distance_km": np.full(n, distance_km[i]),
                    "reschedule_count": rng.binomial(3, 0.15, size=n),
                    "chronic_condition": np.full(n, chronic_condition[i]),
                }
            )
        )

    df = pd.concat(frames, ignore_index=True)
    df["weekday"] = df["scheduled_for"].dt.day_name()

    # ---- outcome model -------------------------------------------------------
    # Coefficients are tuned so that the Bayes-optimal AUC of the generated
    # data lands around 0.75 -- the upper end of what published no-show
    # models achieve on real data -- instead of trivially ~1.0.
    z = (
        -1.35
        + 0.048 * (df["lead_days"] - 7)
        - 0.64 * df["sms_reminders"]
        + 3.00 * (df["prior_noshow_rate"] - 0.18)
        - 0.019 * (df["age"] - 45)
        + 0.72 * (df["insurance"] == "self_pay")
        + 0.48 * (df["distance_km"] > 20)
        + 0.40 * (df["weekday"] == "Monday")
        + 0.32 * (df["hour"] >= 15)
        + 0.24 * df["reschedule_count"]
        - 0.40 * df["chronic_condition"]
        + rng.logistic(0.0, 0.25, size=len(df))
    )
    probability = 1.0 / (1.0 + np.exp(-z))
    df["no_show"] = rng.binomial(1, probability)

    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df["appointment_id"] = [f"APT-{i:07d}" for i in range(len(df))]
    return df[COLUMNS]


def save_appointments(df: pd.DataFrame, path) -> None:
    """Write the dataset to CSV, creating parent directories as needed."""
    from pathlib import Path

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic clinic appointments")
    parser.add_argument("--patients", type=int, default=1200)
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="data/appointments.csv")
    args = parser.parse_args()

    data = generate_appointments(n_patients=args.patients, days=args.days, seed=args.seed)
    save_appointments(data, args.out)
    print(
        f"Wrote {len(data):,} appointments ({data['no_show'].mean():.2%} no-show) to {args.out}"
    )
