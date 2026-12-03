"""
Train the models for the SleepSense project.

Dataset: Sleep Health & Daily Performance Dataset (Kaggle, 100,000 records, CC0).

Problem 1 (Classification): predict a person's sleep disorder risk
                            (Healthy / Mild / Moderate / Severe).
Problem 2 (Regression):     predict their sleep quality score (1-10).

For each problem we train three algorithms and compare them:
  - Logistic Regression / Linear Regression  (simple baseline)
  - Random Forest                            (many trees voting)
  - Gradient Boosting                        (trees built one after another,
                                              each fixing the last one's mistakes)
The best model on the test set is saved for the website.

Run:  .venv/bin/python train.py
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "sleep_health_dataset.csv"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
SEED = 42

# Inputs a person can answer about themselves (no lab tests or sleep trackers needed)
CATEGORICAL = ["gender", "mental_health_condition", "chronotype"]
NUMERIC = [
    "age",
    "bmi",
    "sleep_duration_hrs",
    "sleep_latency_mins",
    "wake_episodes_per_night",
    "nap_duration_mins",
    "weekend_sleep_diff_hrs",
    "stress_score",
    "work_hours_that_day",
    "steps_that_day",
    "caffeine_mg_before_bed",
    "alcohol_units_before_bed",
    "screen_time_before_bed_mins",
    "heart_rate_resting_bpm",
    "room_temperature_celsius",
    "exercise_day",
    "shift_work",
    "sleep_aid_used",
]
FEATURES = CATEGORICAL + NUMERIC
RISK_ORDER = ["Healthy", "Mild", "Moderate", "Severe"]

# Friendly names used in charts, the website and the report
LABELS = {
    "gender": "Gender",
    "mental_health_condition": "Mental health",
    "chronotype": "Chronotype",
    "age": "Age",
    "bmi": "BMI",
    "sleep_duration_hrs": "Sleep duration",
    "sleep_latency_mins": "Time to fall asleep",
    "wake_episodes_per_night": "Night wakings",
    "nap_duration_mins": "Nap length",
    "weekend_sleep_diff_hrs": "Weekend sleep shift",
    "stress_score": "Stress",
    "work_hours_that_day": "Work hours",
    "steps_that_day": "Steps",
    "caffeine_mg_before_bed": "Caffeine before bed",
    "alcohol_units_before_bed": "Alcohol before bed",
    "screen_time_before_bed_mins": "Screen time before bed",
    "heart_rate_resting_bpm": "Resting heart rate",
    "room_temperature_celsius": "Room temperature",
    "exercise_day": "Exercised",
    "shift_work": "Shift work",
    "sleep_aid_used": "Sleep aid used",
}


# ---------------------------------------------------------------- 1. Load
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    for c in CATEGORICAL + ["sleep_disorder_risk"]:
        df[c] = df[c].astype(str)
    return df


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ]
    )


def importances(pipe: Pipeline, X: pd.DataFrame, y: pd.Series, scoring: str) -> list[dict]:
    """Permutation importance: how much the score drops when one input is shuffled.
    Works the same way for every model type, so the three models can be compared."""
    sample = X.sample(4000, random_state=SEED)
    r = permutation_importance(
        pipe, sample, y.loc[sample.index], n_repeats=4, random_state=SEED,
        scoring=scoring, n_jobs=-1,
    )
    vals = np.clip(r.importances_mean, 0, None)
    vals = vals / vals.sum()
    return [
        {"feature": LABELS[f], "importance": round(float(v), 4)}
        for f, v in sorted(zip(X.columns, vals), key=lambda kv: -kv[1])
    ]


# ---------------------------------------------------------------- 2. Classification
def train_classifier(df: pd.DataFrame) -> dict:
    X, y = df[FEATURES], df["sleep_disorder_risk"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=3000),
        "Random Forest": RandomForestClassifier(
            n_estimators=150, max_depth=16, min_samples_leaf=4, n_jobs=-1, random_state=SEED
        ),
        "Gradient Boosting": HistGradientBoostingClassifier(
            max_iter=400, learning_rate=0.08, random_state=SEED
        ),
    }
    results, fitted = [], {}
    for name, model in candidates.items():
        pipe = Pipeline([("prep", preprocessor()), ("model", model)])
        cv = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="accuracy", n_jobs=5)
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        results.append(
            {
                "model": name,
                "cv_accuracy": round(cv.mean(), 4),
                "test_accuracy": round(accuracy_score(y_te, pred), 4),
                "test_f1_macro": round(f1_score(y_te, pred, average="macro"), 4),
            }
        )
        fitted[name] = pipe
        print(f"\n[CLASSIFICATION] {name}  (CV accuracy {cv.mean():.4f})")
        print(classification_report(y_te, pred, digits=3))

    best = max(results, key=lambda r: (r["test_f1_macro"], r["cv_accuracy"]))
    best_pipe = fitted[best["model"]]
    joblib.dump(best_pipe, MODELS / "classifier.joblib", compress=3)
    pred = best_pipe.predict(X_te)
    report = classification_report(y_te, pred, output_dict=True)
    return {
        "results": results,
        "best": best["model"],
        "labels": RISK_ORDER,
        "test_size": len(y_te),
        "confusion_matrix": confusion_matrix(y_te, pred, labels=RISK_ORDER).tolist(),
        "per_class": {
            c: {k: round(report[c][k], 4) for k in ("precision", "recall", "f1-score", "support")}
            for c in RISK_ORDER
        },
        "feature_importance": importances(best_pipe, X_te, y_te, "f1_macro"),
    }


# ---------------------------------------------------------------- 3. Regression
def train_regressor(df: pd.DataFrame) -> dict:
    X, y = df[FEATURES], df["sleep_quality_score"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    candidates = {
        "Linear Regression": LinearRegression(),
        "Random Forest": RandomForestRegressor(
            n_estimators=150, max_depth=16, min_samples_leaf=4, n_jobs=-1, random_state=SEED
        ),
        "Gradient Boosting": HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.08, random_state=SEED
        ),
    }
    results, fitted = [], {}
    for name, model in candidates.items():
        pipe = Pipeline([("prep", preprocessor()), ("model", model)])
        cv = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="r2", n_jobs=5)
        pipe.fit(X_tr, y_tr)
        pred = pipe.predict(X_te)
        results.append(
            {
                "model": name,
                "cv_r2": round(cv.mean(), 4),
                "test_r2": round(r2_score(y_te, pred), 4),
                "test_mae": round(mean_absolute_error(y_te, pred), 4),
            }
        )
        fitted[name] = pipe
        print(f"[REGRESSION] {name}: CV R2={cv.mean():.4f}  R2={results[-1]['test_r2']}  "
              f"MAE={results[-1]['test_mae']}")

    best = max(results, key=lambda r: (r["test_r2"], r["cv_r2"]))
    best_pipe = fitted[best["model"]]
    joblib.dump(best_pipe, MODELS / "regressor.joblib", compress=3)
    return {
        "results": results,
        "best": best["model"],
        "test_size": len(y_te),
        "feature_importance": importances(best_pipe, X_te, y_te, "r2"),
    }


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    df = load_data()
    print(f"Loaded {len(df)} rows, {df.duplicated().sum()} duplicates.")
    print(df["sleep_disorder_risk"].value_counts())

    metrics = {
        "dataset": {
            "rows": len(df),
            "columns": df.shape[1],
            "risk_counts": {c: int((df["sleep_disorder_risk"] == c).sum()) for c in RISK_ORDER},
        },
        "classification": train_classifier(df),
        "regression": train_regressor(df),
        # options shown in the website's drop-downs
        "options": {c: sorted(df[c].unique().tolist()) for c in CATEGORICAL},
    }
    (MODELS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("\nBest classifier:", metrics["classification"]["best"])
    print("Best regressor: ", metrics["regression"]["best"])
    print("Saved models/ classifier.joblib, regressor.joblib, metrics.json")
