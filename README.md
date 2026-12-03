# SleepSense: Sleep Disorder & Sleep Quality Prediction

**Status:** done   ·   **Started:** 2026-12-01
**Event:** college AI mini project

An AI mini project that predicts, from everyday lifestyle data:

1. **Which sleep disorder a person likely has** (None / Insomnia / Sleep Apnea): *classification*
2. **Their sleep quality score (1–10)**: *regression*

A Flask website lets you move sliders (sleep hours, stress, steps, BMI, blood pressure…) and see both predictions update live, plus a model report page.

## Problem statement
Sleep disorders often go undiagnosed because people don't connect them to their daily habits.
Using basic lifestyle and health measurements, can a machine learning model flag a likely
sleep disorder and estimate how well a person sleeps?

## Dataset
**Sleep Health and Lifestyle Dataset** (Kaggle, CC0):
https://www.kaggle.com/datasets/uom190346a/sleep-health-and-lifestyle-dataset

374 people, 13 columns: Gender, Age, Occupation, Sleep Duration, Quality of Sleep, Physical Activity
Level, Stress Level, BMI Category, Blood Pressure, Heart Rate, Daily Steps, Sleep Disorder.
Class balance: None 219, Sleep Apnea 78, Insomnia 77.

## Method
- **Cleaning:** split "126/83" blood pressure into systolic/diastolic; merge "Normal Weight" into "Normal".
- **Preprocessing:** one-hot encoding (Gender, Occupation, BMI) + standard scaling (numbers), in a scikit-learn `Pipeline`.
- **Models compared** (80/20 split, 5-fold cross-validation on the training part):

| Task | Model | CV score | Test score |
|---|---|---|---|
| Classification | Logistic Regression | 90.3% acc | 96.0% acc, F1 0.942 |
| Classification | Decision Tree (depth 4) | 89.0% acc | 92.0% acc, F1 0.880 |
| Classification | **Random Forest** ★ | 89.0% acc | **97.3% acc, F1 0.957** |
| Regression | Linear Regression | R² 0.928 | R² 0.968, MAE 0.116 |
| Regression | Decision Tree (depth 5) | R² 0.954 | R² 0.986, MAE 0.039 |
| Regression | **Random Forest** ★ | R² 0.968 | **R² 0.990, MAE 0.036** |

★ = saved and used by the website.

**Findings:** sleep duration and stress level are the biggest drivers of sleep quality; BMI category
and blood pressure separate sleep apnea from the rest; short sleep + high stress points to insomnia.

**Limitations:** the dataset is small and partly synthetic with many repeated rows, so scores are higher
than they would be on real patients. It is a learning demo, not a medical tool.

## Project structure
```
data/Sleep_health_and_lifestyle_dataset.csv   dataset
train.py                                      cleaning + training + evaluation
models/                                       saved models + metrics.json (made by train.py)
app.py                                        Flask web server + /predict API
templates/index.html, static/                 website UI
```

## How to run
```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python train.py      # trains models, prints reports, writes models/
.venv/bin/python app.py        # open http://127.0.0.1:5000
```
On Windows use `.venv\Scripts\python` instead of `.venv/bin/python`.

## Website
- **Try it:** drop-downs and sliders grouped into About you / Your typical day / Your body. Predictions update live: disorder with per-class probabilities, a sleep-quality score on a red-to-green scale, tips, and a 24-hour clock that draws your night's sleep (assumes a 07:00 wake-up). Three example people load with one click.
- **How the models did:** comparison tables, confusion matrix, feature importance bars, and the decision tree's rules.
- **About the project:** problem, data, method, findings, limitations.

## Log
- 2026-12-01: picked problem, trained models, built website
- 2026-12-01: redesigned website (light, plain layout, 24-hour sleep clock), moved to ~/Projects/sleepsense
