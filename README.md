<h1 align="center">🏥 ED Admission AI</h1>

<p align="center"><b>Predicting hospital admission the moment triage ends, using 126,173 real emergency department visits that span the COVID-19 pandemic.</b></p>

<p align="center">
  <a href="https://kbkzarea.github.io/ED-Admission-Prediction-AI/"><img src="https://img.shields.io/badge/▶%20LIVE%20DEMO-Try%20the%20model-E5484D?style=for-the-badge"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white">
  <img src="https://img.shields.io/badge/scikit--learn-1.9-F7931E?logo=scikitlearn&logoColor=white">
  <img src="https://img.shields.io/badge/XGBoost-3.4-189FDD">
  <img src="https://img.shields.io/badge/Explainable%20AI-TreeSHAP-6E40C9">
  <img src="https://img.shields.io/badge/ED%20visits-126%2C173-B71C1C">
  <img src="https://img.shields.io/badge/Test%20ROC--AUC-0.868-2E7D32">
</p>

<p align="center">
  <a href="https://kbkzarea.github.io/ED-Admission-Prediction-AI/"><img src="images/demo_hero.jpg" alt="ED Admission AI live demo" width="100%"></a>
</p>

| 126,173 | 0.868 | 87% | 3.2 / day | 0.14 s |
|:---:|:---:|:---:|:---:|:---:|
| real ED visits | ROC-AUC on unseen 2021 patients | of admissions flagged at triage | average error of the daily bed forecast | to score 14,842 patients |

Machine Learning Capstone · Group 5 · AI Model Building &amp; Development Bootcamp, Tuwaiq Academy

---

## ▶ Try it live

**[https://kbkzarea.github.io/ED-Admission-Prediction-AI/](https://kbkzarea.github.io/ED-Admission-Prediction-AI/)**

The real trained model (600 XGBoost trees) runs **entirely in your browser**, with no server. Pick a real 2021 patient the model never saw, or change age, triage grade, complaint, arrival or vital signs, and get instantly:

- the **probability of hospital admission** and a bed / discharge decision
- a **SHAP explanation** showing which factors push the prediction up or down
- the **real outcome** for preset patients, so you can see when the model is right and when it is wrong

<p align="center"><a href="https://kbkzarea.github.io/ED-Admission-Prediction-AI/"><img src="images/demo_live_model.jpg" width="90%"></a></p>

The same page shows the model's **daily bed demand forecast** against reality for every day of January to July 2021:

<p align="center"><a href="https://kbkzarea.github.io/ED-Admission-Prediction-AI/#forecast"><img src="images/demo_bed_forecast.jpg" width="90%"></a></p>

---

## The problem: every minute and every bed counts

Emergency departments are among the most crowded places in any hospital. Patients wait in the ED while a ward bed is found, and the hospital usually learns that a bed is needed **only after the doctor decides**. That delay is a known driver of crowding, long waits and stressed staff.

So we asked one question:

> **At the moment the triage nurse finishes the first assessment, can we already tell which patients will need a hospital bed?**

If the answer is yes, the hospital can prepare beds, staff and transfers **earlier**, and management can see the expected admission demand for each shift in advance.

The project is framed as a simulated request from a hospital's **Decision Support Department** to an **AI & Data Science team**, with 14 business rules that the solution must meet (one row per visit, no leakage, only triage-time information, explainability, privacy, and decision support that never replaces the clinician).

<details>
<summary><b>The 14 business rules (click to open)</b></summary>

| Rule | Requirement |
|---|---|
| BR-01 Unit of analysis | Each observation is one unique ED visit |
| BR-02 Data integration | Triage and admission tables joined on a validated visit ID |
| BR-03 Target definition | Admission = documented transfer from the ED to an inpatient ward |
| BR-04 Prediction timing | Only information available at the end of the initial triage |
| BR-05 Leakage prevention | No post-triage outcomes or discharge information as features |
| BR-06 Data quality | Missing values, duplicates, inconsistent categories, invalid values and outliers investigated and handled |
| BR-07 Feature engineering | Every engineered feature has a clinical or operational reason |
| BR-08 Model reliability | Independent validation and test sets, several metrics, not accuracy alone |
| BR-09 Temporal stability | Performance checked across time periods for data drift |
| BR-10 Patient segmentation | Clusters built without the admission target |
| BR-11 Operational value | Supports early estimation of admission demand and resource planning |
| BR-12 Explainability | Clear explanation of predictions, important features and limitations |
| BR-13 Patient privacy | Confidentiality kept throughout processing and reporting |
| BR-14 Decision support | Supports management decisions, never replaces clinical judgment |

</details>

---

## From a dataset to a real hospital decision

This is not a model trained for a score. It is a working answer to a real operational problem, tested on **real future patients** the model had never seen.

| The hospital's real problem | What our solution delivers |
|---|---|
| Beds are requested only after the doctor decides, so patients wait in a crowded ED | An admission probability **at the end of triage**, before any decision is made: **87% of real admissions flagged** (7,583 of 8,696) on 2021 patients |
| Management cannot see tomorrow's ward demand | A **daily admission forecast** with an average error of **3.2 admissions per day** on 2021 patients |
| Staff do not know which patient groups need beds most | **Four patient pathways**, found without the target: referred visits are admitted **76%** of the time, low-urgency visits only **15%** |
| Hospital data is messy and changes over time | We **found a broken admission label** (Aug 2021), **measured the COVID-19 shift**, and showed when and why the model weakens, so the hospital knows when to retrain |
| A black-box model cannot be trusted in healthcare | Every decision is explained: feature reasons, error analysis by triage grade, age and month, and clear limits |

**What makes this solution stand out:**
- **Tested like the real world:** trained on 2017 to 2020 and judged once on 2021, the way a hospital would actually use it
- **Beats the baseline where it matters:** higher AUC (0.868 vs 0.853), higher PR-AUC (0.884 vs 0.860) and more admissions caught (recall 0.872 vs 0.846), with almost the same precision (0.812 vs 0.814)
- **Fast enough for live use:** scores 14,842 visits in 0.14 seconds
- **Honest about its weak spots:** low-urgency admissions and children are named as risks, with a plan to fix them
- **Two independent solutions** that reach the same conclusion, which makes the result stronger

---

## Highlights

| | |
|---|---|
| 🏥 **Real hospital data** | 143,582 triage records and 143,280 admission records from a large teaching hospital, March 2017 to 2022 |
| 🧹 **Data detective work** | Found and removed a hidden **label break in August 2021** that would have silently poisoned any model trained on it |
| 🦠 **COVID-19 inside the data** | Measured how the pandemic changed admissions inside every triage grade, and caught a COVID wave in the test period |
| 🧠 **5 model families, 40+ experiments** | Logistic Regression, KNN, Random Forest, XGBoost and SVM, each with tuning curves and overfitting analysis |
| 🎯 **Final model** | Tuned XGBoost: **ROC-AUC 0.868** and **recall 0.872** on unseen future patients (Jan to Jul 2021) |
| 🛏️ **Admissions caught early** | **7,583 of 8,696** real admissions flagged at the end of triage |
| 🧭 **4 patient pathways** | Found **without the target**, with admission rates from 15% to 76% |
| 🔁 **Two complete solutions** | A research edition and a deployment-minded edition, compared head to head on the same patients |

---

## The data

Open-access emergency department records from a large teaching hospital, published for research with a peer-reviewed data paper.

| Table | Size | What it contains |
|---|---|---|
| `ED_triage.csv` | 143,582 × 28 | What the nurse records at triage: age, gender, arrival type, chief complaint (ICD-10), triage answers, pain, AVPU, vital signs, triage grade |
| `ED_admission.csv` | 143,280 × 26 | What happened after triage: discharge or admission, length of stay, outcome, services |

- **Target:** `HospitalAdmission` = 1 if the patient was moved to a hospital ward, 0 if discharged from the ED
- **Data dictionary:** [`data/Tables_Descriptions.docx`](data/Tables_Descriptions.docx)
- **Source:** [Mendeley Data, vhzyyktrz5](https://data.mendeley.com/datasets/vhzyyktrz5/1) (CC BY 4.0) · [Dataset paper, Data in Brief (2024)](https://doi.org/10.1016/j.dib.2024.110827)

---

## Our approach

```mermaid
flowchart LR
    A[Business request<br/>14 rules] --> B[Data audit<br/>2 tables]
    B --> C[Cleaning<br/>label break found]
    C --> D[Time-based split<br/>test = 2021]
    D --> E[EDA<br/>train only]
    E --> F[26 triage-time<br/>features]
    F --> G[5 model families<br/>+ tuning]
    G --> H[Final model<br/>+ threshold]
    H --> I[Error analysis<br/>+ COVID months]
    D --> J[Clustering<br/>K-Means + GMM]
    F --> K[PCA]
    I --> L[Recommendations<br/>to management]
    J --> L
```

### 1. The data detective story: a label that suddenly breaks

The monthly admission rate collapses from **56% in July 2021 to 3% in August and 0% afterwards**, while **76% of the "not admitted" patients suddenly stay 3+ days**. That is not a real drop in admissions. It is a change or failure in how admissions were recorded.

We tested whether the label could be rebuilt from length of stay: the rule matched the known label only 87% to 93% of the time, so repairing it would mislabel thousands of visits. **Decision: keep only visits before 1 August 2021.** Without this check, a model would quietly learn from wrong answers.

<p align="center"><img src="images/02_label_break.jpg" width="85%"></p>

**Cleaning funnel (every step documented):**

| Step | Visits |
|---|---:|
| Raw triage records | 143,582 |
| Drop 174 exact duplicates | 143,408 |
| Keep the earliest triage for repeated codes (re-triage) | 143,346 |
| One-to-one join with the admission table (42 ambiguous codes removed) | 143,182 |
| Drop links where triage and admission are more than 1 day apart | 143,113 |
| Keep visits before 1 Aug 2021 (label break) | 126,208 |
| Drop 35 "not admitted" visits that stayed over 30 days | **126,173** |

Invalid readings (diastolic ≥ systolic, respiratory rate of 1) were set to missing, never deleted as visits. Extreme but possible vital signs were **kept on purpose**: in an ED, the extreme patients are exactly the ones we must detect (low-oxygen outliers were admitted 76.6% of the time vs 49.7%).

### 2. COVID-19, seen through the data

The dataset covers the full arc of the pandemic, and the data shows it clearly:

- **The same triage grade meant a lower chance of admission during COVID.** Grade 1: 80.7% → 60.5%. Grade 2: 74.1% → 54.2%. Grade 3: 49.1% → 38.6%.
- The dataset paper explains part of it: during COVID, the hospital's rules for transfer and discharge changed, so the meaning of "admitted" depends on the period.
- COVID complaints (ICD-10 `U07`) were admitted **83.9%** of the time.
- We turned this insight into a feature, `covid_period`, and later proved its value: removing it costs the final model **0.007 AUC** on 2021 patients.

<p align="center"><img src="images/03_covid_effect.jpg" width="85%"></p>

### 3. Features: only what the nurse knows at triage

Everything recorded after triage (discharge, stay length, services, outcome) was removed to stop leakage. The final model uses **26 features (173 columns after encoding)**:

| Origin | Count | Features |
|---|---:|---|
| Taken from the data | 14 | age, gender, 5 vital signs, triage grade, 4 triage answer codes, operational_patient, arrival type |
| Regrouped | 3 | `pain_cat` (pain in 4 bands), `avpu_cat` (alert / not alert / missing), `cc3` (ICD-10 category: 855 codes → 498 groups) |
| Engineered | 9 | 4 `_measured` flags for vitals, `cc_letter`, `hour_sin`, `hour_cos`, `weekend`, `covid_period` |

**Key insight:** vital signs are missing for 72% to 82% of visits, and the missingness follows the triage level (recorded almost only at level 3). So *whether* a vital was measured tells the model which path the patient took. The `_measured` flags capture that signal, and median imputation inside each pipeline matched KNN imputation while being about 20× faster.

### 4. Models: five families, tuned and stress-tested

All models were trained on 2017 to 2020 and compared on validation. Every model also faced a **time check**: train up to August 2020, predict September to December 2020.

| Model | Train AUC | Validation AUC | Gap | Time check AUC |
|---|---:|---:|---:|---:|
| **XGBoost (tuned, final)** | 0.870 | **0.863** | **0.006** | 0.728 |
| XGBoost (default) | 0.878 | 0.865 | 0.014 | 0.722 |
| Random Forest | 0.890 | 0.860 | 0.031 | 0.719 |
| Logistic Regression (baseline) | 0.853 | 0.853 | 0.000 | 0.710 |
| KNN (k = 51, manhattan) | 0.857 | 0.848 | 0.010 | 0.733 |
| SVM (RBF) | 0.877 | 0.845 | 0.031 | 0.703 |

<p align="center"><img src="images/04_model_comparison.jpg" width="85%"></p>

**What the tuning experiments showed:** in every model, complexity helps at first and then only adds overfitting. KNN with k = 1 reaches train AUC 0.988 but cross-validation 0.696. Random Forest without a leaf limit memorises the training set (0.999 vs 0.834). XGBoost with learning rate 0.3 overfits (gap 0.052). The final XGBoost (depth 4, learning rate 0.05, 600 trees) came from 3-fold grid search and has the **smallest gap of all tree models**.

The drop to about 0.70 to 0.73 on the later period, while train and validation gaps stay small, revealed **data drift, not overfitting**: the hospital itself changed over time.

### 5. Results on future patients

The test set (January to July 2021, 14,842 visits) was sealed and used **once**, at the very end. The decision threshold (0.478) was chosen on validation to catch at least 85% of admissions.

| Metric | Final XGBoost | Baseline (Logistic Regression) |
|---|---:|---:|
| **ROC-AUC** | **0.868** | 0.853 |
| **PR-AUC** | **0.884** | 0.860 |
| **Recall** | **0.872** | 0.846 |
| Precision | 0.812 | 0.814 |
| F1 | **0.841** | 0.830 |
| Accuracy | **0.807** | 0.797 |

- **7,583 of 8,696 admissions caught** at the end of triage
- Trains in about 12 seconds on 111,331 visits and scores 14,842 visits in **0.14 seconds**

<p align="center"><img src="images/05_test_results.jpg" width="85%"></p>

### 6. Error analysis and stability: we looked where the model fails

A strong overall score can hide weak groups, so we broke the errors down:

- **Low-urgency (grade 4) admissions are almost always missed** (98.9%): only 9.4% of grade 4 patients are admitted, so the model learned "grade 4 goes home"
- **Children (0 to 14) are missed 64.6% of the time**, and injury codes 64% to 77%
- **Grade 1 and patients over 65 get many false alarms**

By month, AUC ranges from **0.78 to 0.88**. The lowest months, **April and May 2021**, are a **COVID wave** where 83% to 85% of patients were admitted. The model is not broken there: the situation changed. This is exactly why we recommend **monthly monitoring and retraining**.

<p align="center"><img src="images/06_covid_months.jpg" width="85%"></p>

### 7. Patient segmentation: four triage pathways, found without the target

Using K-Means on 6 scaled triage features (age, triage grade, ambulance, referral, low-urgency path, number of vitals measured), and **never** the admission label, the ED splits into four clear pathways:

| Pathway | Share of visits | Admitted |
|---|---:|---:|
| 🔴 Urgent, few vitals recorded (grades 1 to 2, older) | 55.9% | **69%** |
| 🟠 Full vitals recorded (grade 3) | 21.2% | 53% |
| ⚪ Low-urgency path (young, mostly injuries) | 19.1% | 15% |
| 🟤 Referred from another center or city | 3.9% | **76%** |

A Gaussian Mixture Model, tuned for stability across random seeds, found **the same four groups** (adjusted Rand index **0.983** with K-Means). The admission rates were added only after clustering, and they range from 15% to 76%: the pathways are real and useful for bed planning.

<p align="center"><img src="images/07_patient_segments.jpg" width="85%"></p>

### 8. PCA: tested honestly, and rejected

PCA needs 119 of 173 components for 95% of the variance (110 for 90%), and the first two explain under 10%. With PCA, Logistic Regression drops from 0.853 to 0.843 AUC. Most columns are one-hot categories with little shared variance, so PCA cuts columns but loses signal. **Decision: not used in the final model.**

---

## Two complete solutions

This repository contains **two full end-to-end solutions** to the same business problem. Both clean the same raw data, train all five model families, cluster with K-Means and GMM, run PCA and report on the 14 business rules. They differ in philosophy.

| | **Solution 1: Research edition (main)** | **Solution 2: Deployment-minded edition** |
|---|---|---|
| Notebook | [`Solution_1_ED_Capstone_Final.ipynb`](Solution_1_ED_Capstone_Final.ipynb) | [`Solution_2_ED_Capstone_Unified.ipynb`](Solution_2_ED_Capstone_Unified.ipynb) |
| Goal | Best prediction and deepest analysis, following all 17 parts of the capstone guide | Strict time-based protocol, as a hospital would run it in production |
| Visits | 126,173 | 126,305 (slightly different cleaning rules) |
| Features | 26 (173 columns), including vitals, `_measured` flags, `covid_period`, `operational_patient` | 10 (141 columns), excluding undocumented codes such as `operational_patient` |
| Validation | Random 80/20 split of 2017 to 2020, 5-fold and 3-fold CV, plus a time check | Two expanding forward folds (train on the past, validate on the next 6 months) |
| Test period | Jan to Jul 2021 (14,842 visits) | Mar to 1 Aug 2021 (11,748 visits) |
| Extras | Tuning curves for every model, error analysis by group and month, cluster interpretation | Probability calibration (Jan to Feb 2021), daily admission demand forecast, grade-aware thresholds, business-rule audit table |
| Final model | XGBoost (depth 4, lr 0.05, 600 trees) | XGBoost (depth 4, lr 0.1, 300 trees), calibrated |
| **Test ROC-AUC** | **0.868** | **0.863** |
| Recall / Precision | 0.872 / 0.812 (threshold 0.478) | 0.934 / 0.797 (threshold 0.41) |
| Unique strength | Highest ranking power, richest analysis | Calibrated probabilities (Brier 0.139) and a built-in daily demand report (average error 4.3 admissions per day) |

**Head to head on the same patients.** Because the two test periods differ, we also scored both final models on the **11,658 visits they share (March to July 2021)**:

| | Solution 1 | Solution 2 |
|---|---:|---:|
| ROC-AUC | **0.874** | 0.864 |
| Better AUC in | **every month** (Mar to Jul) | |

The difference (+0.011 AUC, 95% bootstrap CI 0.008 to 0.013) comes mainly from two features that only Solution 1 uses: `covid_period` and `operational_patient`. Solution 2 chooses a higher-recall threshold, so it catches more admissions at the cost of more false alarms.

**What each one represents:** Solution 1 answers *"how well can triage data predict admission, and why?"*. Solution 2 answers *"how would we run this safely in a hospital every day?"*. Together they show both the science and the engineering side of the same problem.

---

---

## Engineering highlights

- **Explainable AI in the browser:** we exported the 600 trees with exact float32 thresholds and implemented XGBoost inference and **path-dependent TreeSHAP** in JavaScript ([`docs/assets/engine.js`](docs/assets/engine.js)). Browser predictions match Python to within 0.000001, checked by [`tests/verify_web_engine.js`](tests/verify_web_engine.js)
- **Reproducible pipeline:** [`src/train_final_model.py`](src/train_final_model.py) retrains the final model from the prepared features and prints the test metrics; [`src/export_web_demo.py`](src/export_web_demo.py) rebuilds every number and chart on the demo page
- **Leakage-safe by design:** every encoder is fitted inside a scikit-learn `Pipeline` on training rows only, the test year is sealed until the end, and post-triage columns are removed before modelling
- **Daily demand forecast:** summing each patient's admission probability per day turns patient-level predictions into a bed planning tool (average error 3.2 admissions per day in 2021)

## Recommendations to hospital management

<p align="center"><img src="images/08_recommendations.jpg" width="85%"></p>

1. **Plan beds early:** use the admission probability after triage to estimate ward demand per shift, not to decide for a single patient
2. **Prepare for referred and urgent groups:** referred visits (76%) and urgent visits with few vitals (69%) are admitted most, so they can trigger early bed requests
3. **Watch the weak groups:** grade 4 admissions and children are often missed, so they need clinician review and, in the next version, per-group thresholds
4. **Monitor and retrain:** check AUC every month and retrain after big shifts such as a COVID wave
5. **Fix the data at the source:** record admissions consistently (the August 2021 break), document undocumented codes, and record vital signs more often

> **Responsible AI:** this is a decision-support prototype for operational planning. Admission always stays the clinician's decision, and the model needs validation on new hospital data before any real use.

---

---

## Repository structure

```
ED-Admission-Prediction-AI/
├── docs/                                   # Live demo (GitHub Pages)
│   ├── index.html
│   └── assets/engine.js, data.js           # In-browser XGBoost + TreeSHAP, exported model
├── src/
│   ├── train_final_model.py                # Train and evaluate the final model
│   ├── export_web_demo.py                  # Export model and demo data to docs/
│   └── icd10_category_names.json
├── tests/verify_web_engine.js              # Browser engine vs Python check
├── Solution_1_ED_Capstone_Final.ipynb      # Main solution: Parts 1 to 17, fully run
├── Solution_2_ED_Capstone_Unified.ipynb    # Second solution: forward validation, calibration, demand
├── data/                                   # Raw data + data dictionary
├── presentation/                           # 37-slide final presentation (PPTX + PDF)
├── images/
└── requirements.txt
```

## How to run

```bash
pip install -r requirements.txt

# 1. Full analysis (cleaning, EDA, features, 5 models, tuning, clustering, PCA)
jupyter notebook Solution_1_ED_Capstone_Final.ipynb     # writes output/ED_features.csv

# 2. Final model and demo assets
python src/train_final_model.py
python src/export_web_demo.py
node tests/verify_web_engine.js

# 3. Open the demo locally
open docs/index.html
```

Tested with Python 3.13, pandas 3.0, scikit-learn 1.9 and XGBoost 3.4. The script reproduces the notebook's final result (ROC-AUC 0.868; other metrics within 0.002).

---

## Team

Built by **Group 5** in the AI Model Building & Development Bootcamp at Tuwaiq Academy.

| Author | GitHub |
|---|---|
| **Kureym Alzarea** | [@kbkzarea](https://github.com/kbkzarea) |
| **Noura Albusayyis** | [@csnoura](https://github.com/csnoura) |
| **Maram Zamdi** | [@maram001-star](https://github.com/maram001-star) |
| **Hassaan Masmali** | [@HassaanA1](https://github.com/HassaanA1) |

## Acknowledgements

- **Tuwaiq Academy**, AI Model Building & Development Bootcamp
- The dataset authors, for publishing open emergency department data for research: [Mendeley Data](https://data.mendeley.com/datasets/vhzyyktrz5/1) (CC BY 4.0) · [Data in Brief, 2024](https://doi.org/10.1016/j.dib.2024.110827)
