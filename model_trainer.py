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
    RepeatedStratifiedKFold
)
from sklearn.metrics import (
    roc_auc_score, confusion_matrix, average_precision_score, brier_score_loss
)
import pickle, os, warnings
from data_loader import (
    FLAG_SCORE, HIGH_SCORE, LOW_PAY_QUANTILE, MIN_PER_CLASS,
    MODEL_C, FIRM_SHARE, RATE_COLS, LOG_COLS, build_preprocessor
)
warnings.filterwarnings("ignore")

# ─── Wellness segments (listed in priority order) ────────────────────────────
# An employee gets the FIRST segment whose rule they match.
LOW_SCORE = 2              # 1–4 survey scales: 1 or 2 counts as low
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

# Differences smaller than this count as "no worse" (equal to three decimals)
ACCEPT_TOLERANCE = 0.0005


def evaluate_inputs(df, y, numeric_cols, categorical_cols, log_cols, folds) -> dict:
    """
    Repeated cross-validation of one set of inputs. The preprocessor is fitted
    inside each fold, so nothing about the test rows leaks into training.
    """
    y = np.asarray(y)
    oof = np.zeros(len(y))
    times_tested = np.zeros(len(y))
    auc, brier = [], []
    for train, test in folds:
        prep = build_preprocessor(numeric_cols, categorical_cols, log_cols)
        fold = LogisticRegression(C=MODEL_C, max_iter=5000)
        fold.fit(prep.fit_transform(df.iloc[train]), y[train])
        p = fold.predict_proba(prep.transform(df.iloc[test]))[:, 1]
        auc.append(roc_auc_score(y[test], p))
        brier.append(brier_score_loss(y[test], p))
        oof[test] += p
        times_tested[test] += 1
    return {
        "oof": oof / times_tested,
        "auc": float(np.mean(auc)),
        "auc_std": float(np.std(auc)),
        "brier": float(np.mean(brier)),
    }


def accept_candidate(current: dict, candidate: dict) -> bool:
    """Acceptance rule: neither AUC nor Brier may get worse on the same folds."""
    return (
        candidate["auc"] >= current["auc"] - ACCEPT_TOLERANCE
        and candidate["brier"] <= current["brier"] + ACCEPT_TOLERANCE
    )


def train_attrition_model(
    df: pd.DataFrame,
    y: pd.Series,
    numeric_cols: list,
    categorical_cols: list,
    random_state: int = 42
) -> dict:
    """
    Compare the previous inputs with the new ones on identical folds, keep the
    new ones only if they pass the acceptance rule, then fit on every row.
    """
    y_array = np.asarray(y)
    n_pos = int(y_array.sum())
    if min(n_pos, len(y_array) - n_pos) < MIN_PER_CLASS:
        raise ValueError(f"Need at least {MIN_PER_CLASS} leavers and {MIN_PER_CLASS} stayers to train.")

    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=random_state)
    folds = list(cv.split(df, y_array))   # the same folds for both

    options = {
        "Previous inputs": (numeric_cols, []),
        "New inputs": (
            [c for c in numeric_cols if c not in RATE_COLS],
            [c for c in LOG_COLS if c in numeric_cols],
        ),
    }
    scores = {
        name: evaluate_inputs(df, y_array, num, categorical_cols, logs, folds)
        for name, (num, logs) in options.items()
    }
    accepted = accept_candidate(scores["Previous inputs"], scores["New inputs"])
    chosen = "New inputs" if accepted else "Previous inputs"
    num_used, log_used = options[chosen]
    best = scores[chosen]

    comparison = pd.DataFrame([
        {
            "Inputs": name,
            "AUC (higher is better)": round(s["auc"], 3),
            "Brier (lower is better)": round(s["brier"], 3),
            "In use": "Yes" if name == chosen else "No",
        }
        for name, s in scores.items()
    ])

    # ── Final model: fitted on every row once evaluation is done ─────────────
    preprocessor = build_preprocessor(num_used, categorical_cols, log_used)
    X = preprocessor.fit_transform(df)
    feature_names = list(preprocessor.get_feature_names_out())
    model = LogisticRegression(C=MODEL_C, max_iter=5000).fit(X, y_array)

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": np.abs(model.coef_[0])
    }).sort_values("importance", ascending=False).head(20)

    return {
        "model": model,
        "preprocessor": preprocessor,
        "X_transformed": X,
        "feature_names": feature_names,
        "numeric_cols": num_used,
        "bootstrap": _bootstrap_coefficients(X, y_array, random_state=random_state),
        "cv_auc_mean": round(best["auc"], 4),
        "cv_auc_std": round(best["auc_std"], 4),
        "brier": round(best["brier"], 4),
        "avg_precision": round(float(average_precision_score(y_array, best["oof"])), 4),
        "feature_importances": importance_df,
        "oof_prob": best["oof"],
        "comparison": comparison,
        "new_inputs_accepted": accepted,
    }


def flag_confidence(bootstrap, X, probs, flag_score: int = FLAG_SCORE) -> np.ndarray:
    """
    "Firm" or "Borderline" for flagged employees, "Not flagged" for the rest.
    Firm means at least FIRM_SHARE of the resampled models also flag them.
    """
    coefs, intercepts = bootstrap
    z = np.asarray(X) @ coefs.T + intercepts
    share = (1 / (1 + np.exp(-z)) >= flag_score / 100).mean(axis=1)
    flagged = np.asarray(probs) >= flag_score / 100
    return np.where(
        ~flagged, "Not flagged",
        np.where(share >= FIRM_SHARE, "Firm", "Borderline")
    )


def risk_tiers(probs, flag_score: int = FLAG_SCORE) -> np.ndarray:
    """Tier for each probability. The one place tiers are decided."""
    probs = np.asarray(probs)
    return np.select(
        [probs >= HIGH_SCORE / 100, probs >= flag_score / 100],
        ["High Risk", "Medium Risk"],
        default="Low Risk"
    )


def flag_metrics(y, scores, flag_score: int = FLAG_SCORE) -> dict:
    """How flagging at this score would have done on cross-validated scores."""
    y = np.asarray(y).astype(int)
    flagged = (np.asarray(scores) >= flag_score / 100).astype(int)
    caught = int((flagged & y).sum())
    return {
        "flagged": int(flagged.sum()),
        "recall": caught / max(int(y.sum()), 1),
        "precision": caught / max(int(flagged.sum()), 1),
        "confusion_matrix": confusion_matrix(y, flagged, labels=[0, 1]),
    }


def fairness_report(
    df: pd.DataFrame, y: pd.Series, scores: np.ndarray, flag_score: int = FLAG_SCORE
) -> pd.DataFrame:
    """
    Compare flagging across groups, using cross-validated scores.
    Groups of under 30 people are too small to judge and are left out.
    """
    y = np.asarray(y)
    flagged = np.asarray(scores) >= flag_score / 100

    groupings = {c: df[c] for c in ("Gender", "MaritalStatus") if c in df.columns}
    if "Age" in df.columns:
        groupings["Age"] = pd.cut(
            df["Age"], [0, 29, 39, 49, np.inf],
            labels=["Under 30", "30-39", "40-49", "50+"]
        )

    def pct(values):
        return round(float(values.mean()) * 100, 1) if len(values) else None

    rows = []
    for trait, groups in groupings.items():
        order = groups.cat.categories if trait == "Age" else sorted(groups.dropna().unique())
        for value in order:
            m = np.asarray(groups == value)
            if m.sum() < 30:
                continue
            rows.append({
                "Trait": trait,
                "Group": str(value),
                "Employees": int(m.sum()),
                "Actually left %": pct(y[m]),
                "Flagged %": pct(flagged[m]),
                "Leavers caught %": pct(flagged[m & (y == 1)]),
                "Stayers wrongly flagged %": pct(flagged[m & (y == 0)]),
            })
    return pd.DataFrame(rows)


def _bootstrap_coefficients(X, y, n_models: int = 200, random_state: int = 42):
    """
    Refit on resampled rows. The spread across these models shows how much a
    What-If result depends on exactly which employees were in the data.
    """
    X, y = np.asarray(X), np.asarray(y)
    rng = np.random.default_rng(random_state)
    coefs, intercepts = [], []
    while len(coefs) < n_models:
        idx = rng.integers(0, len(y), len(y))
        if len(np.unique(y[idx])) < 2:
            continue
        m = LogisticRegression(C=MODEL_C, max_iter=1000).fit(X[idx], y[idx])
        coefs.append(m.coef_[0])
        intercepts.append(m.intercept_[0])
    return np.array(coefs), np.array(intercepts)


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
    categorical_cols: list,
    flag_score: int = FLAG_SCORE
) -> dict:
    """
    Given a single employee dict, return attrition probability and risk tier.
    Raises ValueError if any field the model uses is missing or blank.
    """
    row = pd.DataFrame([employee_dict])
    needed = numeric_cols + categorical_cols
    missing = [c for c in needed if c not in row.columns or pd.isna(row[c].iloc[0])]
    if missing:
        raise ValueError(f"Cannot score this employee. Missing values: {missing}")

    X = preprocessor.transform(row[needed])
    prob = float(attrition_model.predict_proba(X)[0, 1])
    tier = str(risk_tiers([prob], flag_score)[0])
    color = {"High Risk": "#E24B4A", "Medium Risk": "#EF9F27", "Low Risk": "#1D9E75"}[tier]

    return {"probability": round(prob, 4), "risk_tier": tier, "tier_color": color}


# ─── What-If simulator ───────────────────────────────────────────────────────
# Only things an employer can act on. Age, gender, tenure etc. are left out.

# action key -> (label, column it changes)
WHATIF_ACTIONS = {
    "raise_pct": ("Pay raise", "MonthlyIncome"),
    "stop_overtime": ("Stop overtime", "OverTime"),
    "promote": ("Promote", "YearsSinceLastPromotion"),
    "less_travel": ("Reduce business travel", "BusinessTravel"),
    "stock_options": ("Grant stock options", "StockOptionLevel"),
    "JobSatisfaction": ("Improve job satisfaction", "JobSatisfaction"),
    "WorkLifeBalance": ("Improve work-life balance", "WorkLifeBalance"),
    "EnvironmentSatisfaction": ("Improve work environment", "EnvironmentSatisfaction"),
}
# Size used when ranking: percent for pay, points for the 1–4 scales
DEFAULT_SIZE = {key: 1 for key in WHATIF_ACTIONS}
DEFAULT_SIZE["raise_pct"] = 10

_LESS_TRAVEL = {"Travel_Frequently": "Travel_Rarely", "Travel_Rarely": "Non-Travel"}


def apply_actions(employees: pd.DataFrame, actions: dict) -> pd.DataFrame:
    """
    Return a copy of `employees` with the chosen actions applied.
    `actions` maps a WHATIF_ACTIONS key to its size: percent for raise_pct,
    points for the 1–4 scales, True for the rest. Falsy values are ignored.
    """
    out = employees.copy()
    for key, size in actions.items():
        col = WHATIF_ACTIONS[key][1]
        if not size or col not in out.columns:
            continue
        if key == "raise_pct":
            out[col] = out[col] * (1 + size / 100)
        elif key in ("stop_overtime", "promote"):
            out[col] = 0
        elif key == "less_travel":
            out[col] = out[col].replace(_LESS_TRAVEL)
        elif key == "stock_options":
            out[col] = out[col].clip(lower=1)
        else:  # 1–4 scale: add points, never above 4, never lower a value
            out[col] = np.maximum(out[col], np.minimum(out[col] + size, 4))
    return out


def predict_many(model, preprocessor, employees: pd.DataFrame) -> np.ndarray:
    """Attrition probability for every row."""
    return model.predict_proba(preprocessor.transform(employees))[:, 1]


def change_range(bootstrap, preprocessor, before: pd.DataFrame, after: pd.DataFrame):
    """
    90% range of the change in AVERAGE risk (after minus before, as a fraction)
    across the bootstrap models.
    """
    coefs, intercepts = bootstrap

    def mean_risk(frame):
        z = preprocessor.transform(frame) @ coefs.T + intercepts
        return (1 / (1 + np.exp(-z))).mean(axis=0)

    low, high = np.percentile(mean_risk(after) - mean_risk(before), [5, 95])
    return float(low), float(high)


def verdict(low: float, high: float) -> str:
    """Plain-language reading of a 90% range for the change in risk."""
    if high < 0:
        return "Lowers risk"
    if low > 0:
        return "Raises risk: check before use"
    return "Unclear"


def rank_actions(model, bootstrap, preprocessor, employees: pd.DataFrame) -> pd.DataFrame:
    """
    Try each action on its own and sort by how much it lowers average risk.
    Actions that would change nobody are left out.
    """
    before = predict_many(model, preprocessor, employees)
    rows = []
    for key, (label, col) in WHATIF_ACTIONS.items():
        if col not in employees.columns:
            continue
        trial = apply_actions(employees, {key: DEFAULT_SIZE[key]})
        changed = int((trial[col] != employees[col]).sum())
        if not changed:
            continue
        delta = (predict_many(model, preprocessor, trial) - before).mean()
        rows.append({
            "key": key,
            "Action": label,
            "People affected": changed,
            "Risk change (points)": round(float(delta) * 100, 1),
            "Verdict": verdict(*change_range(bootstrap, preprocessor, employees, trial)),
        })
    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values("Risk change (points)")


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

CONSISTENCY_RULES = [
    ("YearsAtCompany", "TotalWorkingYears"),
    ("YearsSinceLastPromotion", "YearsAtCompany"),
    ("YearsInCurrentRole", "YearsAtCompany"),
    ("YearsWithCurrManager", "YearsAtCompany"),
]

# (parent, child): the child's choices depend on the parent's value.
# Choices are read from the data, so only combinations that exist can be picked.
# Pairs whose columns are not in the data are ignored by the app.
DEPENDENCIES = [("Department", "JobRole"), ("JobRole", "JobLevel")]


def validate_employee(values: dict, df: pd.DataFrame, categorical_cols: list):
    """
    Check manually entered values. Returns (errors, warnings).
    Errors block scoring; warnings only flag values outside the training range.
    """
    def fmt(x):
        x = float(x)
        return f"{x:,.0f}" if x.is_integer() else f"{x:,.2f}"

    errors, warns = [], []
    for small, big in CONSISTENCY_RULES:
        if small in values and big in values and values[small] > values[big]:
            errors.append(
                f"{small} ({fmt(values[small])}) cannot be more than "
                f"{big} ({fmt(values[big])})."
            )
    for col, v in values.items():
        if col in categorical_cols:
            continue
        lo, hi = df[col].min(), df[col].max()
        if v < lo or v > hi:
            warns.append(
                f"{col} = {fmt(v)} is outside the range in the training data "
                f"({fmt(lo)} to {fmt(hi)}), so this score is an extrapolation."
            )
    # Pay should fit the job level (checked against people at that level)
    if "MonthlyIncome" in values and "JobLevel" in values and "JobLevel" in df.columns:
        peers = df.loc[df["JobLevel"] == values["JobLevel"], "MonthlyIncome"]
        income = values["MonthlyIncome"]
        if len(peers) >= 20 and not (peers.min() <= income <= peers.max()):
            warns.append(
                f"MonthlyIncome = {fmt(income)} is outside what the data shows for "
                f"Job Level {values['JobLevel']} ({fmt(peers.min())} to {fmt(peers.max())})."
            )
    return errors, warns


def predict_individual(
    attrition_model,
    preprocessor,
    employee_dict: dict,
    numeric_cols: list,
    categorical_cols: list,
    flag_score: int = FLAG_SCORE,
    template: pd.DataFrame | None = None,
) -> dict:
    """
    Score one employee with the trained model and the fitted preprocessor.

    `template` is the training frame (df_clean). Its first row is copied and the
    employee's values written over it, so the row has every column the
    preprocessor saw when it was fitted (it was fitted on the full frame with
    remainder="drop"). Columns the model does not use keep the template's
    values and are ignored.

    Raises ValueError if any field the model uses is missing or blank.
    """
    needed = numeric_cols + categorical_cols
    missing = [c for c in needed if c not in employee_dict or pd.isna(employee_dict[c])]
    if missing:
        raise ValueError(f"Cannot score this employee. Missing values: {missing}")

    if template is None:
        row = pd.DataFrame([employee_dict])
    else:
        row = template.iloc[[0]].copy()
        for c in needed:
            row[c] = employee_dict[c]

    prob = float(attrition_model.predict_proba(preprocessor.transform(row))[0, 1])
    tier = str(risk_tiers([prob], flag_score)[0])
    color = {"High Risk": "#E24B4A", "Medium Risk": "#EF9F27", "Low Risk": "#1D9E75"}[tier]

    return {
        "probability": round(prob, 4),
        "prediction": "Yes" if prob >= flag_score / 100 else "No",
        "risk_tier": tier,
        "tier_color": color,
    }


# ══════════════════════════════════════════════════════════════════════════════
# model_trainer.py  —  ALSO ADD this function (anywhere after `_bootstrap_coefficients`,
# e.g. right below `flag_confidence`). It decides which inputs the manual
# predictor should ask for.
# ══════════════════════════════════════════════════════════════════════════════

def relevant_inputs(
    bootstrap, feature_names, numeric_cols: list, categorical_cols: list, level: int = 90
) -> list:
    """
    Input columns that have a reliable effect on the score.

    An input is relevant if any model feature built from it has a coefficient
    whose `level`% bootstrap range excludes zero (the same 200 resampled models
    used for Firm/Borderline flags and What-If verdicts). Inputs whose range
    straddles zero cannot be told apart from noise, so the form leaves them out.
    Falls back to every input if none pass.
    """
    coefs, _ = bootstrap
    tail = (100 - level) / 2
    lo, hi = np.percentile(coefs, [tail, 100 - tail], axis=0)
    reliable = (lo > 0) | (hi < 0)
    inputs = list(numeric_cols) + list(categorical_cols)

    def sources(name):
        if name == "LowPay":
            return {"MonthlyIncome"}
        if name == "OverTime_x_LowPay":
            return {"MonthlyIncome", "OverTime"}
        # numeric: "X"; log: "X_log"; one-hot: "X_value"
        return {c for c in inputs if name == c or name.startswith(c + "_")}

    keep = set()
    for name, ok in zip(feature_names, reliable):
        if ok:
            keep |= sources(name)
    return [c for c in inputs if c in keep] or inputs
