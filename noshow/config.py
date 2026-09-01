"""Central configuration for NoShow Radar.

Domain constants shared by the data generator, the feature pipeline and the
serving layer, so all three always agree on vocabulary and defaults.
"""

from pathlib import Path

# --------------------------------------------------------------------------
# Domain constants
# --------------------------------------------------------------------------

#: Insurance types supported by the synthetic clinic.
INSURANCE_TYPES = ("public", "private", "self_pay")

#: The clinic operates Monday..Saturday (closed Sundays).
CLINIC_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")

#: Appointment hours.
CLINIC_HOURS = tuple(range(8, 18))  # 08:00 .. 17:00

#: Raw numeric features fed to the model (categoricals are one-hot encoded).
NUMERIC_FEATURES = [
    "lead_days",
    "hour",
    "sms_reminders",
    "prior_noshow_rate",
    "prior_appointments",
    "age",
    "distance_km",
    "reschedule_count",
    "chronic_condition",
]

#: Categorical features that get one-hot encoded.
CATEGORICAL_FEATURES = ["insurance", "weekday"]

#: Age bands used in the fairness report.
AGE_BANDS = ((18, 35, "18-35"), (36, 55, "36-55"), (56, 70, "56-70"), (71, 120, "71+"))

#: Risk tiers used by the scheduling API. Illustrative defaults -- tune them
#: for your clinic's capacity and no-show baseline.
RISK_TIERS = (
    (0.0, 0.15, "low"),
    (0.15, 0.35, "medium"),
    (0.35, 1.01, "high"),
)

#: Recommended interventions per risk tier -- the whole point of predicting
#: no-shows is to *do something* about them.
RECOMMENDED_ACTIONS = {
    "low": "standard SMS reminder is sufficient",
    "medium": "add a confirmation call / WhatsApp reminder 48h before",
    "high": "require 24h confirmation, offer telehealth switch, or plan for overbooking",
}

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------

DEFAULT_ARTIFACT_DIR = Path("artifacts")
DEFAULT_DATA_DIR = Path("data")
