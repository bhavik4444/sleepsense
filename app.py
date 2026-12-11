"""
SleepSense demo website.

Run:  .venv/bin/python app.py     then open http://127.0.0.1:5000
"""

import json
import os
from pathlib import Path

# One-row predictions gain nothing from OpenMP threads, and threaded servers
# (Flask debug, gunicorn --threads) can deadlock inside HistGradientBoosting.
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).parent
MODELS = ROOT / "models"

classifier = joblib.load(MODELS / "classifier.joblib")
regressor = joblib.load(MODELS / "regressor.joblib")
metrics = json.loads((MODELS / "metrics.json").read_text())

app = Flask(__name__)

RISK_ORDER = ["Healthy", "Mild", "Moderate", "Severe"]
NUMERIC_FIELDS = {
    "age": int,
    "bmi": float,
    "sleep_duration_hrs": float,
    "sleep_latency_mins": int,
    "wake_episodes_per_night": int,
    "nap_duration_mins": int,
    "weekend_sleep_diff_hrs": float,
    "stress_score": float,
    "work_hours_that_day": float,
    "steps_that_day": int,
    "caffeine_mg_before_bed": int,
    "alcohol_units_before_bed": float,
    "screen_time_before_bed_mins": int,
    "heart_rate_resting_bpm": int,
    "room_temperature_celsius": float,
    "exercise_day": int,
    "shift_work": int,
    "sleep_aid_used": int,
}
TEXT_FIELDS = ["gender", "mental_health_condition", "chronotype"]

ADVICE = {
    "Healthy": "No sleep disorder risk pattern. Your habits look like the people in the data "
    "who sleep well. Keep the routine steady.",
    "Mild": "Some early warning signs. One or two habits are pulling your sleep down; "
    "fixing them usually brings people back to healthy.",
    "Moderate": "Several risk factors together. People with this pattern often have trouble "
    "falling or staying asleep. Worth changing the habits below.",
    "Severe": "Many risk factors at once. This pattern is linked to a likely sleep disorder. "
    "Please talk to a doctor; this site cannot diagnose anything.",
}

# Habits a person can actually change: (field, healthier value, how to say it)
CHANGES = [
    ("sleep_duration_hrs", lambda v: max(v, 7.5), "Sleep 7.5 hours instead of {v:g}"),
    ("stress_score", lambda v: min(v, 4.0), "Bring stress down from {v:g} to 4"),
    ("wake_episodes_per_night", lambda v: min(v, 1), "Wake up at most once a night (now {v:g})"),
    ("sleep_latency_mins", lambda v: min(v, 15), "Fall asleep within 15 min (now {v:g})"),
    ("bmi", lambda v: min(v, 24.0), "Reach a BMI of 24 (now {v:g})"),
    ("alcohol_units_before_bed", lambda v: 0.0, "Skip alcohol before bed"),
    ("caffeine_mg_before_bed", lambda v: 0, "Skip caffeine before bed"),
    ("screen_time_before_bed_mins", lambda v: min(v, 20), "Cut screens before bed to 20 min"),
    ("work_hours_that_day", lambda v: min(v, 8.0), "Work 8 hours instead of {v:g}"),
    ("shift_work", lambda v: 0, "Move off shift work"),
    ("room_temperature_celsius", lambda v: 19.0 if v > 21 or v < 17 else v,
     "Keep the bedroom near 19 °C (now {v:g})"),
]


def risk_score(probs) -> float:
    """Expected risk level from 0 (Healthy) to 3 (Severe), shown as 0-100."""
    return float(sum(i * p for i, p in enumerate(probs)) / 3 * 100)


def ordered_probs(X: pd.DataFrame):
    p = classifier.predict_proba(X)
    idx = [list(classifier.classes_).index(c) for c in RISK_ORDER]
    return p[:, idx]


def what_if(row: dict, base_risk: float, base_quality: float) -> list[dict]:
    """Re-run both models with one habit changed at a time."""
    rows, names = [], []
    for field, better, text in CHANGES:
        new = better(row[field])
        if new == row[field]:
            continue
        rows.append({**row, field: new})
        names.append(text.format(v=row[field]))
    if not rows:
        return []
    X = pd.DataFrame(rows)
    probs = ordered_probs(X)
    quality = regressor.predict(X)
    out = []
    for name, p, q in zip(names, probs, quality):
        r = risk_score(p)
        gain_q = float(q) - base_quality
        if base_risk - r < 2 and gain_q < 0.15:
            continue
        out.append({
            "change": name,
            "risk": RISK_ORDER[int(p.argmax())],
            "risk_drop": round(base_risk - r, 1),
            "quality_gain": round(gain_q, 1),
        })
    out.sort(key=lambda d: (-round(d["risk_drop"] / 10), -d["quality_gain"]))
    out = out[:5]
    if len(out) >= 2:
        # all suggested habits at once
        combined = dict(row)
        for field, better, text in CHANGES:
            if any(o["change"] == text.format(v=row[field]) for o in out):
                combined[field] = better(row[field])
        Xc = pd.DataFrame([combined])
        p = ordered_probs(Xc)[0]
        out.append({
            "change": "All of these together",
            "risk": RISK_ORDER[int(p.argmax())],
            "risk_drop": round(base_risk - risk_score(p), 1),
            "quality_gain": round(float(regressor.predict(Xc)[0]) - base_quality, 1),
            "combined": True,
        })
    return out


@app.get("/")
def index():
    return render_template("index.html", metrics=metrics)


@app.post("/predict")
def predict():
    data = request.get_json(force=True)
    try:
        row = {k: cast(data[k]) for k, cast in NUMERIC_FIELDS.items()}
        row.update({k: str(data[k]) for k in TEXT_FIELDS})
    except (KeyError, ValueError) as e:
        return jsonify({"error": f"Bad or missing field: {e}"}), 400

    X = pd.DataFrame([row])
    probs = ordered_probs(X)[0]
    risk = RISK_ORDER[int(probs.argmax())]
    score = risk_score(probs)
    quality = min(max(float(regressor.predict(X)[0]), 1), 10)

    return jsonify(
        {
            "risk": risk,
            "risk_score": round(score, 1),
            "probabilities": {c: round(float(p), 3) for c, p in zip(RISK_ORDER, probs)},
            "quality": round(quality, 1),
            "advice": ADVICE[risk],
            "what_if": what_if(row, score, quality),
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
