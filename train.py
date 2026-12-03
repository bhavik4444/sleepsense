"""
Train the models for the SleepSense project.

Problem 1 (Classification): predict a person's sleep disorder
                            (None / Insomnia / Sleep Apnea) from lifestyle data.
Problem 2 (Regression):     predict their sleep quality score (1-10).

For each problem we train three algorithms and compare them:
  - Logistic Regression / Linear Regression  (simple baseline)
  - Decision Tree                            (easy to explain)
  - Random Forest                            (many trees voting)
The best model on the test set is saved for the website.

Run:  .venv/bin/python train.py
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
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
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

ROOT = Path(__file__).parent
DATA = ROOT / "data" / "Sleep_health_and_lifestyle_dataset.csv"
MODELS = ROOT / "models"
MODELS.mkdir(exist_ok=True)
SEED = 42

CATEGORICAL = ["Gender", "Occupation", "BMI Category"]
NUMERIC = [
    "Age",
    "Sleep Duration",
    "Physical Activity Level",
    "Stress Level",
    "Systolic BP",
    "Diastolic BP",
    "Heart Rate",
    "Daily Steps",
]
FEATURES = CATEGORICAL + NUMERIC


# ---------------------------------------------------------------- 1. Load & clean
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    # "Sleep Disorder" is blank for healthy people in some copies of the file
    df["Sleep Disorder"] = df["Sleep Disorder"].fillna("None")
    # "Normal Weight" and "Normal" mean the same thing
    df["BMI Category"] = df["BMI Category"].replace({"Normal Weight": "Normal"})
    # "126/83" -> two numeric columns
    bp = df["Blood Pressure"].str.split("/", expand=True).astype(int)
    df["Systolic BP"], df["Diastolic BP"] = bp[0], bp[1]
    return df.drop(columns=["Person ID", "Blood Pressure"])


def preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", StandardScaler(), NUMERIC),
        ]
    )


def feature_names(pipe: Pipeline) -> list[str]:
    names = pipe.named_steps["prep"].get_feature_names_out()
    return [n.split("__", 1)[1] for n in names]


def importances(pipe: Pipeline) -> list[dict]:
    model = pipe.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return []
    # add one-hot columns back together so "Occupation" shows as one feature
    raw = dict(zip(feature_names(pipe), model.feature_importances_))
    grouped = {}
    for name, val in raw.items():
        base = next((c for c in CATEGORICAL if name.startswith(c + "_")), name)
        grouped[base] = grouped.get(base, 0) + val
    return [
        {"feature": k, "importance": round(float(v), 4)}
        for k, v in sorted(grouped.items(), key=lambda kv: -kv[1])
    ]


# ---------------------------------------------------------------- 2. Classification
def train_classifier(df: pd.DataFrame) -> dict:
    X, y = df[FEATURES], df["Sleep Disorder"]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED
    )
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "Decision Tree": DecisionTreeClassifier(max_depth=4, random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=6, random_state=SEED
        ),
    }
    results, fitted = [], {}
    for name, model in candidates.items():
        pipe = Pipeline([("prep", preprocessor()), ("model", model)])
        cv = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="accuracy")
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
        print(f"\n[CLASSIFICATION] {name}")
        print(classification_report(y_te, pred, digits=3))

    best = max(results, key=lambda r: (r["test_f1_macro"], r["cv_accuracy"]))
    best_pipe = fitted[best["model"]]
    joblib.dump(best_pipe, MODELS / "classifier.joblib")
    labels = list(best_pipe.classes_)
    tree = fitted["Decision Tree"]
    return {
        "results": results,
        "best": best["model"],
        "labels": labels,
        "confusion_matrix": confusion_matrix(
            y_te, best_pipe.predict(X_te), labels=labels
        ).tolist(),
        "feature_importance": importances(best_pipe),
        "tree_rules": export_text(
            tree.named_steps["model"], feature_names=feature_names(tree), decimals=1
        ),
    }


# ---------------------------------------------------------------- 3. Regression
def train_regressor(df: pd.DataFrame) -> dict:
    X, y = df[FEATURES], df["Quality of Sleep"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED)
    candidates = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(max_depth=5, random_state=SEED),
        "Random Forest": RandomForestRegressor(
            n_estimators=200, max_depth=8, random_state=SEED
        ),
    }
    results, fitted = [], {}
    for name, model in candidates.items():
        pipe = Pipeline([("prep", preprocessor()), ("model", model)])
        cv = cross_val_score(pipe, X_tr, y_tr, cv=5, scoring="r2")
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
        print(f"[REGRESSION] {name}: R2={results[-1]['test_r2']}  MAE={results[-1]['test_mae']}")

    best = max(results, key=lambda r: (r["test_r2"], r["cv_r2"]))
    joblib.dump(fitted[best["model"]], MODELS / "regressor.joblib")
    return {
        "results": results,
        "best": best["model"],
        "feature_importance": importances(fitted[best["model"]]),
    }


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    df = load_data()
    print(f"Loaded {len(df)} rows. Disorder counts:\n{df['Sleep Disorder'].value_counts()}")

    metrics = {
        "dataset": {
            "rows": len(df),
            "disorder_counts": df["Sleep Disorder"].value_counts().to_dict(),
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
