# SleepSense: Sleep Disorder Risk & Sleep Quality Prediction

**Status:** done   ·   **Started:** 2026-12-01
**Event:** college AI mini project
**Live site:** https://sleepsense-2qza.onrender.com (free Render plan, first load can take ~50 s)

An AI mini project that predicts, from things a person can tell us about their sleep and their day:

1. **Their sleep disorder risk level** (Healthy / Mild / Moderate / Severe): *classification*
2. **Their sleep quality score (1–10)**: *regression*

A Flask website lets you move sliders (sleep hours, time to fall asleep, stress, caffeine, BMI, mental health…) and see both predictions update live, plus a "what would help most" list that re-runs the models with one habit changed at a time.

## Problem statement
Most sleep disorders go undiagnosed because sleep studies are expensive and people don't connect poor
sleep to their habits. Using simple self-reported information, can a machine learning model estimate
a person's sleep disorder risk and sleep quality, and tell them which habit to change first?

## Dataset
**Sleep Health & Daily Performance Dataset** (Kaggle, CC0):
https://www.kaggle.com/datasets/mohankrishnathalla/sleep-health-and-daily-performance-dataset

100,000 records, 32 columns, no missing values, no duplicates. Synthetic, calibrated against published
sleep research. Risk levels: Healthy 54,156 · Mild 33,479 · Moderate 8,299 · Severe 4,066.

21 inputs are used (3 categorical: gender, mental health condition, chronotype; 18 numeric: age, BMI,
sleep duration, time to fall asleep, night wakings, nap, weekend sleep shift, stress, work hours, steps,
caffeine, alcohol, screen time, resting heart rate, room temperature, exercise, shift work, sleep aid).

## Method
- **Preprocessing:** one-hot encoding + standard scaling inside a scikit-learn `Pipeline`.
- **Models compared** (80/20 stratified split, 5-fold cross-validation on the training part):

| Task | Model | CV score | Test score |
|---|---|---|---|
| Classification | Logistic Regression | 82.8% acc | 82.7% acc, F1 0.728 |
| Classification | Random Forest (150 trees) | 91.6% acc | 92.0% acc, F1 0.810 |
| Classification | **Gradient Boosting** ★ | 94.2% acc | **94.3% acc, F1 0.855** |
| Regression | Linear Regression | R² 0.755 | R² 0.755, MAE 0.599 |
| Regression | Random Forest (150 trees) | R² 0.814 | R² 0.819, MAE 0.515 |
| Regression | **Gradient Boosting** ★ | R² 0.826 | **R² 0.829, MAE 0.500** |

★ = saved and used by the website. F1 is macro-averaged over the four levels.

**Findings:** mental health, sleep duration and stress drive disorder risk the most, then BMI, night
wakings and time to fall asleep. Sleep duration alone explains about half of sleep quality. Every
classification mistake is off by just one level; occupation barely matters once habits are known.

**Limitations:** the data is synthetic, so the models learn the patterns built into it. It is a
learning project, not a medical tool.

## Project structure
```
data/sleep_health_dataset.csv     dataset
train.py                          training + evaluation, writes models/
models/                           saved pipelines + metrics.json
app.py                            Flask web server + /predict API (with what-if suggestions)
templates/index.html, static/     website UI
render.yaml                       Render deployment config
```

## How to run
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python train.py      # ~2 minutes, trains models, prints reports, writes models/
.venv/bin/python app.py        # open http://127.0.0.1:5000
```
On Windows use `.venv\Scripts\python` instead of `.venv/bin/python`.

## Website
- **Try it:** sliders grouped into About you / Your sleep / Your day / Before bed. Shows the risk level with a meter and per-level probabilities, expected sleep quality, a 24-hour sleep clock, and the habit changes that would help most. `?preset=healthy|mild|severe` loads an example person.
- **How the models did:** comparison tables, confusion matrix, per-level scores, feature importance.
- **About the project:** problem, data, method, findings, limitations.

## Log
- 2026-12-01: picked problem, trained models, built website
- 2026-12-03: hosted on Render; switched to the 100,000-record dataset, Gradient Boosting models, 4 risk levels and what-if suggestions
