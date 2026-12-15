"""Train and evaluate the final model (tuned XGBoost) from the prepared features.

Run Solution_1_ED_Capstone_Final.ipynb first: it writes output/ED_features.csv
(126,173 cleaned visits with the 26 triage-time features and the train/validation/test split).

    python src/train_final_model.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
FEATURES_CSV = ROOT / "output" / "ED_features.csv"
MODEL_PATH = ROOT / "models" / "final_xgb.joblib"

NUM = ["age", "BlooddpressurSystol", "BlooddpressurDiastol", "PulseRate", "RespiratoryRate", "O2Saturation",
       "hour_sin", "hour_cos"]
FLAGS = ["bp_measured", "PulseRate_measured", "RespiratoryRate_measured", "O2Saturation_measured",
         "operational_patient", "weekend", "covid_period"]
CAT = ["gender", "arrival_type", "TriageGrade", "CriticalStatus", "StuporStatus", "MentalDistress",
       "MaterialDistress", "pain_cat", "avpu_cat", "cc3", "cc_letter"]
FEATURES = NUM + FLAGS + CAT
TARGET = "HospitalAdmission"
THRESHOLD = 0.478  # chosen on validation: highest precision with recall >= 0.85


def build_model():
    prep = ColumnTransformer([
        ("num", "passthrough", NUM),          # trees handle NaN themselves, no scaling needed
        ("flags", "passthrough", FLAGS),
        ("cat", OneHotEncoder(handle_unknown="ignore"), [c for c in CAT if c != "cc3"]),
        ("cc3", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), ["cc3"]),
    ], sparse_threshold=0)
    xgb = XGBClassifier(n_estimators=600, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                        n_jobs=2, random_state=42, eval_metric="logloss")
    return Pipeline([("p", prep), ("m", xgb)])


def load_features():
    df = pd.read_csv(FEATURES_CSV, parse_dates=["visit_dt"])
    df[CAT] = df[CAT].astype(str)
    return df


def main():
    df = load_features()
    dev, test = df[df.split != "test"], df[df.split == "test"]
    model = build_model().fit(dev[FEATURES], dev[TARGET])

    p = model.predict_proba(test[FEATURES])[:, 1]
    y = test[TARGET].to_numpy()
    y_hat = (p >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, y_hat).ravel()
    print(f"Trained on {len(dev):,} visits (2017-2020), tested on {len(test):,} visits (Jan-Jul 2021)")
    print(f"ROC-AUC   {roc_auc_score(y, p):.3f}")
    print(f"PR-AUC    {average_precision_score(y, p):.3f}")
    print(f"Recall    {recall_score(y, y_hat):.3f}")
    print(f"Precision {precision_score(y, y_hat):.3f}")
    print(f"F1        {f1_score(y, y_hat):.3f}")
    print(f"Accuracy  {accuracy_score(y, y_hat):.3f}")
    print(f"TN {tn:,} | FP {fp:,} | FN {fn:,} | TP {tp:,}")

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print("Saved", MODEL_PATH.relative_to(ROOT))


if __name__ == "__main__":
    main()
