"""Export the trained model and demo data for the browser demo (docs/).

Writes docs/assets/data.js with:
  - the 600 XGBoost trees (exact float32 thresholds and node covers, used for TreeSHAP)
  - the encoded column names
  - real 2021 test patients used as presets, the daily admission forecast, monthly AUC
  - the raw monthly admission rate (to show the August 2021 label break)

    python src/train_final_model.py
    python src/export_web_demo.py
"""
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from train_final_model import CAT, FEATURES, MODEL_PATH, ROOT, TARGET, load_features

OUT = ROOT / "docs" / "assets" / "data.js"
NAMES = json.loads((ROOT / "src" / "icd10_category_names.json").read_text())

PRESETS = [  # (label, query on the 2021 test set, target probability to pick a typical case)
    ("Older patient, GI bleeding", 'cc3=="K92" and age>=65 and HospitalAdmission==1', 0.9),
    ("Young adult, head injury", 'cc3=="S09" and age>=18 and age<=35 and HospitalAdmission==0', 0.08),
    ("COVID-19 patient", 'cc3=="U07" and HospitalAdmission==1', 0.85),
    ("Middle-aged, chest pain", 'cc3=="R07" and age>=40 and age<=60', 0.45),
    ("Child, injury", 'age<=12 and cc_letter in ["S","T"]', 0.15),
    ("Referred from another center", 'arrival_type=="referred_center" and HospitalAdmission==1', 0.8),
    ("Breathing problem, elderly", 'cc3=="R06" and age>=70 and HospitalAdmission==1', 0.92),
    ("Low-urgency multiple injuries", 'cc3=="T07" and TriageGrade=="4" and HospitalAdmission==0', 0.05),
]


def export_trees(model):
    booster = model.named_steps["m"].get_booster()
    learner = json.loads(booster.save_raw("json").decode())["learner"]
    base = float(learner["learner_model_param"]["base_score"].strip("[]"))
    f32 = lambda v: float(np.float32(v))
    trees = [[t["left_children"], t["right_children"], t["split_indices"],
              [f32(v) for v in t["split_conditions"]], [int(d) for d in t["default_left"]],
              [round(f32(h), 4) for h in t["sum_hessian"]]]
             for t in learner["gradient_booster"]["model"]["trees"]]
    names = list(model.named_steps["p"].get_feature_names_out())
    return {"base_score": base, "names": names, "trees": trees}


def raw_monthly_rate():
    t = pd.read_csv(ROOT / "data" / "ED_triage.csv")
    a = pd.read_csv(ROOT / "data" / "ED_admission.csv")
    t = t.drop_duplicates("triage_code", keep=False)
    a = a.drop_duplicates("triage_code", keep=False)
    j = t.merge(a[["triage_code", "DischargeFromED"]], on="triage_code")
    ym = j.admission_year.astype(str) + "-" + j.admission_month.astype(str).str.zfill(2)
    return (1 - j.groupby(ym).DischargeFromED.mean()).round(3).to_dict()


def main():
    model = joblib.load(MODEL_PATH)
    df = load_features()
    te = df[df.split == "test"].copy()
    te["p"] = model.predict_proba(te[FEATURES])[:, 1]
    te["hour"] = (np.round(np.degrees(np.arctan2(te.hour_sin, te.hour_cos)) / 15) % 24).astype(int)

    presets = []
    for name, query, target in PRESETS:
        s = te.query(query)
        r = s.iloc[(s.p - target).abs().argsort()[:1]].iloc[0]
        rec = {}
        for c in FEATURES + ["hour"]:
            v = r[c]
            rec[c] = None if isinstance(v, float) and math.isnan(v) else (v.item() if hasattr(v, "item") else v)
        rec.update(name=name, date=str(r.visit_dt.date()), actual=int(r[TARGET]), p_python=round(float(r.p), 6))
        presets.append(rec)

    daily = te.groupby(te.visit_dt.dt.date).agg(visits=("p", "size"), actual=(TARGET, "sum"), expected=("p", "sum"))
    daily = daily.reset_index().rename(columns={"visit_dt": "date"})
    daily["date"] = daily["date"].astype(str)
    monthly = te.groupby(te.visit_dt.dt.month).apply(
        lambda g: pd.Series({"n": len(g), "rate": g[TARGET].mean(), "auc": roc_auc_score(g[TARGET], g.p)}))
    monthly = monthly.reset_index().rename(columns={"visit_dt": "month"})

    known = {n.split("cc3__cc3_")[1] for n in model.named_steps["p"].get_feature_names_out() if n.startswith("cc3__cc3_")}
    complaints = [{"code": c, "name": NAMES[c]} for c in NAMES if c in known]

    ui = {"presets": presets, "daily": daily.round(2).to_dict("records"), "monthly": monthly.round(3).to_dict("records"),
          "raw_monthly": raw_monthly_rate(), "complaints": complaints}
    OUT.write_text("window.MODEL=" + json.dumps(export_trees(model), separators=(",", ":")) + ";\n"
                   + "window.UI=" + json.dumps(ui, separators=(",", ":"), default=str) + ";\n")
    mae = (daily.expected - daily.actual).abs().mean()
    print(f"Wrote {OUT.relative_to(ROOT)} | {len(presets)} presets | daily forecast MAE {mae:.2f} admissions/day")


if __name__ == "__main__":
    main()
