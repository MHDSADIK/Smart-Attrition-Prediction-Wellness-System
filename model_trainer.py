"""
model_trainer.py
================
Trains two models:
  1. Attrition Classifier  → L2-regularised logistic regression
  2. Wellness Segmenter    → per-employee rules + recommendations

Both results can be pickled and reloaded.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    train_test_split, cross_val_score, RepeatedStratifiedKFold
)
from sklearn.metrics import (
    classification_report, roc_auc_score, confusion_matrix,
    precision_recall_curve, average_precision_score
)
import pickle, os, warnings
warnings.filterwarnings("ignore")

# ─── Wellness segments (listed in priority order) ────────────────────────────
# An employee gets the FIRST segment whose rule they match.
LOW_SCORE = 2              # 1–4 survey scales: 1 or 2 counts as low
LOW_PAY_QUANTILE = 0.25    # bottom quarter of this company's monthly income
STAGNANT_PROMO_YEARS = 4   # more than this many years since promotion
STAGNANT_MIN_TENURE = 3    # and more than this many years at the company

WELLNESS_RULES = {
    "overtime_low_pay": {
        "label": "Overworked & Underpaid",
        "color": "#E24B4A",
        "icon": "🔴",
        "rule": "Works overtime and is in the bottom pay quarter",
        "recommendations": [
            "Review pay against market and internal bands within 30 days",
            "Cap overtime and plan cover for the extra work",
            "Pay or give time off for overtime already worked",
        ]
    },
    "burnout": {
        "label": "Burnout Risk",
        "color": "#EF6A27",
        "icon": "🟠",
        "rule": "Works overtime and rates job satisfaction or work-life balance low",
        "recommendations": [
            "Manager 1:1 on workload within two weeks",
            "Redistribute tasks to reduce overtime",
            "Offer flexible hours and EAP counselling",
        ]
    },
    "low_sat_low_pay": {
        "label": "Disengaged & Underpaid",
        "color": "#D4537E",
        "icon": "🟠",
        "rule": "Low job satisfaction and in the bottom pay quarter",
        "recommendations": [
            "Include in the next pay equity review",
            "Agree an upskilling plan with a budget",
            "Hold a stay interview to find what would help",
        ]
    },
    "low_wellbeing": {
        "label": "Low Wellbeing",
        "color": "#EF9F27",
        "icon": "🟡",
        "rule": "Low job satisfaction and low work-life balance",
        "recommendations": [
            "Hold a stay interview to find the main cause",
            "Offer flexible or remote working",
            "Share EAP and mental health support",
        ]
    },
    "stagnant_career": {
        "label": "Career Stagnation",
        "color": "#7F77DD",
        "icon": "🔵",
        "rule": "Over 4 years without promotion and over 3 years at the company",
        "recommendations": [
            "Discuss career goals and promotion criteria",
            "Offer job rotation or a stretch assignment",
        ]
    },
    "healthy": {
        "label": "No Wellness Flags",
        "color": "#1D9E75",
        "icon": "🟢",
        "rule": "Matches none of the rules above",
        "recommendations": [
            "Keep regular check-ins and current programmes",
        ]
    },
}


# ─── Attrition Model ──────────────────────────────────────────────────────────

def train_attrition_model(
    X_transformed: np.ndarray,
    y: pd.Series,
    feature_names: list,
    test_size: float = 0.2,
    random_state: int = 42
) -> dict:
    """
    Train the attrition classification model.
    Returns a results dict with model, metrics, and feature importances.
    """                                                                              
    
    
    # ── Split ─────────────────────────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_transformed, y, test_size=test_size,
        random_state=random_state, stratify=y
    )

    # ── Model ────────────────────────────────────────────────────────────────
    # No class weighting: it would distort the probabilities shown in the app.
    model = LogisticRegression(C=0.1, max_iter=5000)
    model.fit(X_train, y_train)

    # ── Evaluate ──────────────────────────────────────────────────────────────
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_prob)
    avg_prec = average_precision_score(y_test, y_prob)
    report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    # ── Cross-val AUC (repeated, so one lucky split cannot drive it) ──────────
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=random_state)
    cv_scores = cross_val_score(model, X_transformed, y, cv=cv, scoring="roc_auc")

    # ── Final model: refit on every row once evaluation is done ──────────────
    model = LogisticRegression(C=0.1, max_iter=5000).fit(X_transformed, y)

    # ── Feature importances: size of each coefficient ────────────────────────
    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": np.abs(model.coef_[0])
    }).sort_values("importance", ascending=False).head(20)

    return {
        "model": model,
        "roc_auc": round(roc_auc, 4),
        "avg_precision": round(avg_prec, 4),
        "cv_auc_mean": round(cv_scores.mean(), 4),
        "cv_auc_std": round(cv_scores.std(), 4),
        "classification_report": report,
        "confusion_matrix": cm,
        "feature_importances": importance_df,
        "X_test": X_test,
        "y_test": y_test,
        "y_prob_test": y_prob,
    }


# ─── SHAP Explainer ───────────────────────────────────────────────────────────

def compute_shap_values(model, X_transformed: np.ndarray, feature_names: list):
    """
    Per-feature contributions in log-odds for every row. For a linear model
    this is the exact (independent-feature) SHAP value, so shap isn't needed.
    """
    X = np.asarray(X_transformed)
    values = (X - X.mean(axis=0)) * model.coef_[0]
    return values, X, feature_names


# ─── Wellness segmentation ───────────────────────────────────────────────────

def train_wellness_model(df: pd.DataFrame) -> dict:
    """
    Assign every employee to one wellness segment using WELLNESS_RULES.
    Nothing is fitted; the name is kept so existing imports still work.
    A rule whose column is absent never matches.
    """
    def col(name):
        if name not in df.columns:
            return pd.Series(np.nan, index=df.index)
        return pd.to_numeric(df[name], errors="coerce")

    overtime = df["OverTime"].astype(str).str.strip().str.lower().isin(
        ["yes", "y", "true", "1", "1.0"]
    )
    income = col("MonthlyIncome")
    low_pay = income <= income.quantile(LOW_PAY_QUANTILE)
    low_sat = col("JobSatisfaction") <= LOW_SCORE
    low_wlb = col("WorkLifeBalance") <= LOW_SCORE
    stagnant = (
        (col("YearsSinceLastPromotion") > STAGNANT_PROMO_YEARS)
        & (col("YearsAtCompany") > STAGNANT_MIN_TENURE)
    )

    conditions = {
        "overtime_low_pay": overtime & low_pay,
        "burnout": overtime & (low_sat | low_wlb),
        "low_sat_low_pay": low_sat & low_pay,
        "low_wellbeing": low_sat & low_wlb,
        "stagnant_career": stagnant,
    }
    segments = np.select(
        list(conditions.values()), list(conditions.keys()), default="healthy"
    )

    profiles = {}
    for priority, (key, info) in enumerate(WELLNESS_RULES.items(), start=1):
        mask = segments == key
        if not mask.any():
            continue
        profiles[key] = {
            **info,
            "priority": priority,
            "size": int(mask.sum()),
            "mean_satisfaction": float(col("JobSatisfaction")[mask].mean()),
            "mean_wlb": float(col("WorkLifeBalance")[mask].mean()),
            "mean_overtime": float(overtime[mask].mean()),
            "mean_income": float(income[mask].mean()),
        }

    return {"segments": segments, "profiles": profiles}


# ─── Inference helpers ────────────────────────────────────────────────────────

def predict_individual(
    attrition_model,
    preprocessor,
    employee_dict: dict,
    numeric_cols: list,
    categorical_cols: list
) -> dict:
    """
    Given a single employee dict, return attrition probability and risk tier.
    """
    row = pd.DataFrame([employee_dict])

    # Ensure all expected columns are present
    for col in numeric_cols:
        if col not in row.columns:
            row[col] = 0
    for col in categorical_cols:
        if col not in row.columns:
            row[col] = "Unknown"

    X = preprocessor.transform(row[numeric_cols + categorical_cols])
    prob = float(attrition_model.predict_proba(X)[0, 1])

    if prob >= 0.7:
        risk_tier = "High Risk"
        tier_color = "#E24B4A"
    elif prob >= 0.4:
        risk_tier = "Medium Risk"
        tier_color = "#EF9F27"
    else:
        risk_tier = "Low Risk"
        tier_color = "#1D9E75"

    return {"probability": round(prob, 4), "risk_tier": risk_tier, "tier_color": tier_color}


def run_whatif(
    attrition_model,
    preprocessor,
    base_employee: dict,
    changed_fields: dict,
    numeric_cols: list,
    categorical_cols: list
) -> dict:
    """
    Return attrition probability for baseline and modified employee.
    """
    baseline = predict_individual(attrition_model, preprocessor, base_employee, numeric_cols, categorical_cols)

    modified = base_employee.copy()
    modified.update(changed_fields)
    modified_result = predict_individual(attrition_model, preprocessor, modified, numeric_cols, categorical_cols)

    delta = modified_result["probability"] - baseline["probability"]
    return {
        "baseline": baseline,
        "modified": modified_result,
        "delta": round(delta, 4),
        "direction": "improved" if delta < 0 else "worsened",
    }


# ─── Save / Load ──────────────────────────────────────────────────────────────

def save_models(artifacts: dict, path: str = "models/"):
    """Pickle all model artifacts to disk."""
    os.makedirs(path, exist_ok=True)
    for name, obj in artifacts.items():
        with open(os.path.join(path, f"{name}.pkl"), "wb") as f:
            pickle.dump(obj, f)


def load_models(path: str = "models/") -> dict:
    """Load pickled model artifacts."""
    artifacts = {}
    for fname in os.listdir(path):
        if fname.endswith(".pkl"):
            key = fname.replace(".pkl", "")
            with open(os.path.join(path, fname), "rb") as f:
                artifacts[key] = pickle.load(f)
    return artifacts
