"""Training pipeline for NoShow Radar.

Generates (or loads) synthetic appointments, builds features, trains two
candidate models, evaluates them on a **time-based** holdout (appointments
booked later in the timeline, mimicking real deployment), produces a
calibration table and a fairness report across age bands and insurance
types, then writes:

* ``artifacts/model.joblib``  -- bundle: model, name, threshold, features
* ``artifacts/metrics.json``  -- full evaluation + fairness report
* ``data/appointments.csv``   -- the generated dataset

Usage::

    python -m noshow.train                 # full run
    python -m noshow.train --quick         # tiny smoke run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import AGE_BANDS, DEFAULT_ARTIFACT_DIR, DEFAULT_DATA_DIR
from .data_generator import generate_appointments, save_appointments
from .features import build_features


def _best_f1_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Return the probability threshold that maximises F1 on training data."""
    precision, recall, thresholds = precision_recall_curve(y_true, scores)
    f1 = 2 * precision * recall / np.clip(precision + recall, 1e-12, None)
    best = int(np.nanargmax(f1[:-1]))
    return float(thresholds[best])


def _candidate_models(seed: int) -> dict:
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(max_iter=2000, random_state=seed),
                ),
            ]
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            max_iter=250,
            learning_rate=0.08,
            max_leaf_nodes=15,
            min_samples_leaf=20,
            l2_regularization=0.1,
            random_state=seed,
        ),
    }


def _age_band(age: float) -> str:
    for low, high, label in AGE_BANDS:
        if low <= age <= high:
            return label
    return "unknown"


def _fairness_report(test: pd.DataFrame, scores: np.ndarray) -> dict:
    """No-show rate and ranking quality (ROC-AUC) per demographic subgroup.

    A model can be accurate overall yet systematically worse for one
    subgroup; this report makes such gaps visible instead of hidden.
    """
    report = {}
    test = test.assign(_score=scores, age_band=test["age"].map(_age_band))
    for column, groups in (
        ("insurance", sorted(test["insurance"].unique())),
        ("age_band", sorted(test["age_band"].unique())),
    ):
        entries = []
        for group in groups:
            mask = test[column] == group
            sub = test.loc[mask]
            entry = {
                "n": int(mask.sum()),
                "no_show_rate": round(float(sub["no_show"].mean()), 4),
            }
            if sub["no_show"].nunique() == 2:
                entry["roc_auc"] = round(float(roc_auc_score(sub["no_show"], sub["_score"])), 4)
            else:
                entry["roc_auc"] = None
            entries.append(entry)
        aucs = [e["roc_auc"] for e in entries if e["roc_auc"] is not None]
        report[column] = {"groups": entries, "max_auc_gap": round(max(aucs) - min(aucs), 4) if len(aucs) >= 2 else None}
    return report


def _calibration_table(y_true: np.ndarray, scores: np.ndarray, n_bins: int = 10) -> list[dict]:
    """Predicted vs observed no-show rate per probability decile."""
    frame = pd.DataFrame({"y": y_true, "p": scores, "bin": pd.qcut(pd.Series(scores), q=n_bins, duplicates="drop")})
    table = []
    for bin_id, sub in frame.groupby("bin", observed=True):
        table.append(
            {
                "bin": str(bin_id),
                "n": int(len(sub)),
                "predicted_mean": round(float(sub["p"].mean()), 4),
                "observed_rate": round(float(sub["y"].mean()), 4),
            }
        )
    return table


def train_pipeline(
    n_patients: int = 1200,
    days: int = 90,
    seed: int = 42,
    artifact_dir=DEFAULT_ARTIFACT_DIR,
    data_dir=DEFAULT_DATA_DIR,
    quick: bool = False,
) -> dict:
    """Run the train -> evaluate -> fairness audit -> persist pipeline."""
    if quick:  # small enough for the test-suite to stay fast
        n_patients, days = 150, 40

    artifact_dir = Path(artifact_dir)
    data_dir = Path(data_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # ---- data --------------------------------------------------------------
    appointments = generate_appointments(n_patients=n_patients, days=days, seed=seed)
    save_appointments(appointments, data_dir / "appointments.csv")

    # ---- time-based split: bookings made earlier train the model -----------
    appointments = appointments.sort_values("booked_at").reset_index(drop=True)
    split = int(len(appointments) * 0.8)
    train, test = appointments.iloc[:split], appointments.iloc[split:]
    X_train, y_train = build_features(train), train["no_show"].to_numpy()
    X_test, y_test = build_features(test), test["no_show"].to_numpy()
    feature_columns = list(X_train.columns)
    X_test = X_test.reindex(columns=feature_columns, fill_value=0.0)

    # ---- train & evaluate ----------------------------------------------------
    results = {}
    fitted = {}
    for name, model in _candidate_models(seed).items():
        model.fit(X_train, y_train)
        score_train = model.predict_proba(X_train)[:, 1]
        score_test = model.predict_proba(X_test)[:, 1]
        threshold = _best_f1_threshold(y_train, score_train)
        preds = (score_test >= threshold).astype(int)
        results[name] = {
            "roc_auc": round(float(roc_auc_score(y_test, score_test)), 4),
            "average_precision": round(float(average_precision_score(y_test, score_test)), 4),
            "brier_score": round(float(brier_score_loss(y_test, score_test)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "recall": round(float(recall_score(y_test, preds)), 4),
            "threshold": round(threshold, 4),
        }
        fitted[name] = model

    best_name = max(results, key=lambda n: results[n]["roc_auc"])
    best_scores = fitted[best_name].predict_proba(X_test)[:, 1]

    # ---- explainability + fairness + calibration ------------------------------
    perm = permutation_importance(
        fitted[best_name], X_test, y_test,
        scoring="roc_auc", n_repeats=5, random_state=seed, n_jobs=-1,
    )
    ranked = sorted(zip(feature_columns, perm.importances_mean), key=lambda t: -t[1])
    importance = {k: round(float(v), 4) for k, v in ranked[:10]}

    metrics = {
        "dataset": {
            "appointments": int(len(appointments)),
            "no_show_rate": round(float(appointments["no_show"].mean()), 4),
            "train_rows": int(len(train)),
            "test_rows": int(len(test)),
            "train_booked_window": [str(train["booked_at"].min()), str(train["booked_at"].max())],
            "test_booked_window": [str(test["booked_at"].min()), str(test["booked_at"].max())],
        },
        "models": results,
        "best_model": best_name,
        "feature_importance": importance,
        "calibration": _calibration_table(y_test, best_scores),
        "fairness": _fairness_report(test, best_scores),
    }

    # ---- persist ---------------------------------------------------------------
    joblib.dump(
        {
            "model": fitted[best_name],
            "name": best_name,
            "threshold": results[best_name]["threshold"],
            "features": feature_columns,
        },
        artifact_dir / "model.joblib",
    )
    with open(artifact_dir / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NoShow Radar models")
    parser.add_argument("--patients", type=int, default=1200)
    parser.add_argument("--days", type=int, default=90)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--artifacts", default=str(DEFAULT_ARTIFACT_DIR))
    parser.add_argument("--quick", action="store_true", help="tiny smoke-test run")
    args = parser.parse_args()

    metrics = train_pipeline(
        n_patients=args.patients, days=args.days, seed=args.seed,
        artifact_dir=args.artifacts, quick=args.quick,
    )

    print("\n=== NoShow Radar training report ===")
    ds = metrics["dataset"]
    print(
        f"dataset: {ds['appointments']:,} appointments | no-show {ds['no_show_rate']:.2%} | "
        f"train {ds['train_rows']:,} / test {ds['test_rows']:,}"
    )
    print(f"{'model':<24}{'ROC-AUC':>9}{'PR-AUC':>9}{'Brier':>8}{'recall':>8}")
    for name, r in metrics["models"].items():
        print(
            f"{name:<24}{r['roc_auc']:>9.3f}{r['average_precision']:>9.3f}"
            f"{r['brier_score']:>8.3f}{r['recall']:>8.3f}"
        )
    fairness = metrics["fairness"]
    print(f"\nbest model: {metrics['best_model']}  -> artifacts/model.joblib")
    for section in ("insurance", "age_band"):
        gap = fairness[section]["max_auc_gap"]
        print(f"fairness max AUC gap ({section}): {gap if gap is not None else 'n/a'}")


if __name__ == "__main__":
    main()
