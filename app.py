"""
SleepSense demo website.

Run:  .venv/bin/python app.py     then open http://127.0.0.1:5000
"""

import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, jsonify, render_template, request

ROOT = Path(__file__).parent
MODELS = ROOT / "models"

classifier = joblib.load(MODELS / "classifier.joblib")
regressor = joblib.load(MODELS / "regressor.joblib")
metrics = json.loads((MODELS / "metrics.json").read_text())

app = Flask(__name__)

NUMERIC_FIELDS = {
    "Age": int,
    "Sleep Duration": float,
    "Physical Activity Level": int,
    "Stress Level": int,
    "Systolic BP": int,
    "Diastolic BP": int,
    "Heart Rate": int,
    "Daily Steps": int,
}
TEXT_FIELDS = ["Gender", "Occupation", "BMI Category"]

ADVICE = {
    "None": "No disorder pattern detected. Keep your routine steady.",
    "Insomnia": "Pattern looks like insomnia: short sleep with high stress. "
    "A fixed bedtime, less screen time at night and stress management usually help.",
    "Sleep Apnea": "Pattern looks like sleep apnea, which is linked to high BMI and blood "
    "pressure. Breathing stops during sleep; a doctor can confirm it with a sleep study.",
}


def tips(row: dict) -> list[str]:
    out = []
    if row["Sleep Duration"] < 7:
        out.append("Aim for 7–9 hours of sleep; you are below 7.")
    if row["Stress Level"] >= 7:
        out.append("Stress is high. It is the strongest driver of poor sleep in this data.")
    if row["Daily Steps"] < 6000:
        out.append("Try to walk more: under 6,000 steps a day is linked to worse sleep here.")
    if row["Physical Activity Level"] < 45:
        out.append("Add 45+ minutes of activity a day.")
    if row["BMI Category"] in ("Overweight", "Obese"):
        out.append("A higher BMI raises the risk of sleep apnea.")
    if row["Systolic BP"] >= 135 or row["Diastolic BP"] >= 88:
        out.append("Blood pressure is on the high side; get it checked.")
    return out or ["Your lifestyle numbers look healthy. Keep it up!"]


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
    disorder = classifier.predict(X)[0]
    probs = classifier.predict_proba(X)[0]
    quality = float(regressor.predict(X)[0])

    return jsonify(
        {
            "disorder": disorder,
            "probabilities": {c: round(float(p), 3) for c, p in zip(classifier.classes_, probs)},
            "quality": round(min(max(quality, 1), 10), 1),
            "advice": ADVICE[disorder],
            "tips": tips(row),
        }
    )


if __name__ == "__main__":
    app.run(debug=True)
