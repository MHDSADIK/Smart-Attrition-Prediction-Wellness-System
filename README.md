# 👥 Employee Attrition & Wellness System

A Streamlit dashboard that takes an HR CSV file, trains a logistic regression model to rank employees by attrition risk, compares possible retention actions, and groups employees into rule-based wellness segments with suggested HR actions.

> **Status:** portfolio / learning project. It has no authentication, model persistence or automated tests. See [Limitations](#limitations).

## Contents

- [Features](#features)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Data requirements](#data-requirements)
- [How it works](#how-it-works)
- [Results](#results)
- [Configuration](#configuration)
- [Limitations](#limitations)

## Features

| Tab | What it does |
|---|---|
| 📊 **Overview** | Workforce KPIs; attrition, department, age and income charts; cross-validated metrics; input-set comparison; confusion matrix |
| 🎯 **Individual Risk** | Risk score (0–100), tier and flag confidence per employee. Filter by column or tier, optionally include leavers, download as CSV |
| 🔄 **What-If Simulation** | Ranks single retention actions and tests combined plans for one employee, all current employees, a wellness segment or a department |
| 👥 **Cohort Analysis** | Average risk of current employees and historical attrition % by Department, JobRole, Gender, MaritalStatus, BusinessTravel, Education or JobLevel (those present in the file) |
| 💡 **Wellness** | Segment summary, recommended HR actions and a prioritised follow-up list with CSV download |
| 🧮 **Manual Prediction** | Scores a hypothetical employee, with dependent dropdowns (Department → JobRole → JobLevel) and input validation |

The sidebar provides CSV upload, a currency symbol (₹, $, €, £; display only, no conversion), a flag score slider and the **Train Models** button. Changing the flag score does not require retraining. Changing or removing the file hides the old results.

## Tech stack

| Component | Used for |
|---|---|
| Python 3.10+ | Required by the `X \| None` type syntax in `model_trainer.py` |
| Streamlit 1.50+ | User interface and session state |
| pandas, NumPy | Data handling |
| scikit-learn | Preprocessing pipeline, logistic regression, cross-validation, metrics |
| Plotly | Charts |

## Project structure

```
├── app.py                                  # Streamlit UI (sidebar, landing page, six tabs)
├── data_loader.py                          # CSV validation, preprocessing, shared settings
├── model_trainer.py                        # Training, evaluation, What-If, wellness rules
├── requirements.txt                        # Python dependencies
├── WA_Fn-UseC_-HR-Employee-Attrition.csv   # Sample dataset
└── README.md
```

## Getting started

### Installation

```bash
git clone <your-repo-url>
cd <your-repo>

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Only a minimum Streamlit version is set. The app was tested on Python 3.12 with Streamlit 1.50.0 and 1.68.0.

### Run

```bash
streamlit run app.py
```

1. Upload a CSV in the sidebar (the sample dataset works).
2. Choose a currency and flag score.
3. Click **🚀 Train Models**.
4. Explore the six tabs.

## Data requirements

The sample file is the [IBM HR Analytics Employee Attrition dataset](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset), a fictional dataset with 1,470 rows and 35 columns.

### Required columns

`Age`, `Attrition`, `Department`, `JobSatisfaction`, `MonthlyIncome`, `OverTime`, `YearsAtCompany`, `WorkLifeBalance`

### Validation rules

A file is **rejected** if:

- it cannot be read, has no rows, has duplicate column names or lacks a required column
- any cell in any column is missing
- there are fewer than 20 leavers or 20 stayers
- `Attrition` or `OverTime` is not Yes/No, Y/N, True/False or 1/0
- a known numeric column (required or optional, such as `Age` or `DistanceFromHome`) contains non-numeric values
- `Age` is zero or negative
- `YearsAtCompany` exceeds `TotalWorkingYears`
- `YearsSinceLastPromotion` exceeds `YearsAtCompany`

A **warning** is shown for fewer than 100 rows, satisfaction or work-life values outside 1–4, negative income, or absent optional columns.

### Which columns the model uses

Every column in the file is used as an input, **including columns not listed above**, except:

- the target, `Attrition`
- `Age`, `Gender`, `MaritalStatus` (never used for scoring)
- `EmployeeCount`, `EmployeeNumber`, `Over18`, `StandardHours`
- constant columns, columns whose names start with `Unnamed`, and text columns with a unique value in every row

Remove numeric ID columns with other names before uploading, or they will be treated as features.

## How it works

```
CSV upload
  → validation                      (data_loader.load_and_validate)
  → feature preparation             (data_loader.preprocess)
  → compare two input sets by CV    (model_trainer.train_attrition_model)
  → fit final model on all rows
  → 200 bootstrap refits
  → rule-based wellness segments    (model_trainer.train_wellness_model)
  → dashboard
```

### Preprocessing

| Input | Steps |
|---|---|
| Numeric | Median imputation, standard scaling |
| Categorical | Most-frequent imputation, one-hot encoding (unknown categories ignored) |
| Low-pay flags | `LowPay` and `OverTime_x_LowPay`, then standard scaling |
| Log features | Median imputation, `log1p`, standard scaling |

All of these are fitted inside each cross-validation fold, which prevents test rows leaking into training.

### Model and evaluation

- L2-regularised logistic regression (`C=0.1`), evaluated with 5-fold stratified cross-validation repeated 5 times.
- Two input sets are compared on identical folds:
  - **Previous inputs:** the base features.
  - **New inputs:** drops `DailyRate`, `HourlyRate` and `MonthlyRate`, and adds log versions of `MonthlyIncome`, `YearsAtCompany` and `TotalWorkingYears`.
- The new set is used only if neither AUC nor Brier score is worse (tolerance 0.0005).

### Risk scores

| Tier | Score (default flag score of 40) |
|---|---|
| High | 70 and above |
| Medium | 40 to below 70 |
| Low | Below 40 |

The flag score can be set from 20 to 60 in steps of 5. A flagged employee is **Firm** if at least 80% of the 200 bootstrap models also flag them, otherwise **Borderline**.

### What-If actions

Pay raise (10% when ranking, 5–50% in a plan), stop overtime, promote (sets years since promotion to 0), reduce business travel, grant stock options, and +1 point (maximum 4) for job satisfaction, work-life balance or environment satisfaction.

Each result has a 90% bootstrap range and a verdict: *Lowers risk*, *Raises risk: check before use* or *Unclear*. Pay raise plans also show the extra annual salary cost. The travel action expects the values `Travel_Frequently`, `Travel_Rarely` and `Non-Travel`.

### Wellness segments

Each employee gets the **first** matching rule. These are fixed rules, not a trained model.

| Priority | Segment | Rule |
|---|---|---|
| 1 | Overworked & Underpaid | Works overtime and is in the bottom pay quarter |
| 2 | Burnout Risk | Works overtime, with low job satisfaction or low work-life balance |
| 3 | Disengaged & Underpaid | Low job satisfaction and in the bottom pay quarter |
| 4 | Low Wellbeing | Low job satisfaction and low work-life balance |
| 5 | Career Stagnation | More than 4 years since promotion and more than 3 years at the company |
| 6 | No Wellness Flags | Matches none of the above |

"Low" means 1 or 2 on the 1–4 scale.

### Manual prediction

By default the form asks only for inputs with at least one model coefficient whose 90% bootstrap range excludes zero. Other inputs are filled with typical values from the data. A checkbox shows every model input.

## Results

Measured on the sample dataset (1,470 employees, 237 leavers, 16.1% attrition), with random seed 42, Python 3.12.3, scikit-learn 1.9.1, pandas 3.0.6 and NumPy 2.5.4. The selected model uses 27 input columns, which become 46 features.

| Input set | ROC-AUC | Brier score | Selected |
|---|---|---|---|
| Previous inputs | 0.831 | 0.094 | No |
| New inputs | 0.837 | 0.091 | **Yes** |

| Selected model | Value |
|---|---|
| ROC-AUC (mean ± std) | 0.837 ± 0.029 |
| Average precision | 0.643 |
| Recall at flag score 40 | 49.8% (118 of 237 leavers) |
| Precision at flag score 40 | 70.7% (118 of 167 flags) |

## Limitations

- The score ranks resemblance to past leavers. It is not the probability of leaving within a time period.
- What-If results are associations in historical data, not causal effects.
- Scores in the Individual Risk, What-If, Cohort and Wellness tabs come from a model trained on all rows, including the people being scored. The Overview metrics use cross-validated scores.
- Age, gender and marital status are not used for scoring, but results can still differ between these groups. On the sample dataset at flag score 40, the model caught 64.8% of leavers under 30 and 21.7% of those aged 50 and over. The app does not report this.
- No per-employee explanation of risk scores is provided.
- Only logistic regression is evaluated, and `C` is not tuned.
- Models and results are kept in the Streamlit session only.
- Predictions should support conversations with employees, not decide employment outcomes.

## Configuration

Settings in `data_loader.py`:

| Setting | Default | Meaning |
|---|---|---|
| `FLAG_SCORE` | 40 | Default flag score |
| `HIGH_SCORE` | 70 | Start of the High tier |
| `LOW_PAY_QUANTILE` | 0.25 | Income quantile treated as low pay |
| `MIN_PER_CLASS` | 20 | Minimum leavers and stayers |
| `MODEL_C` | 0.1 | Inverse regularisation strength |
| `FIRM_SHARE` | 0.8 | Bootstrap agreement needed for a Firm flag |

Wellness thresholds (`LOW_SCORE`, `STAGNANT_PROMO_YEARS`, `STAGNANT_MIN_TENURE`) are in `model_trainer.py`.
