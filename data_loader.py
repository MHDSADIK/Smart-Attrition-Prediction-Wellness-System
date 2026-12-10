"""
data_loader.py
==============
Handles CSV upload, column validation, preprocessing, and feature engineering.
Returns clean DataFrames and an (unfitted) ColumnTransformer ready for modeling.

Design notes
------------
* All validation (types, ranges, consistency, missing values) lives in
  `load_and_validate`. `preprocess` only transforms.
* Imputation happens INSIDE the sklearn pipeline (fit on train only), so there
  is no leakage from imputing on the full dataset before the train/test split.
* `strict_missing=True` keeps your original behaviour (reject files with any
  missing values). Set it to False to warn and let the pipeline impute instead.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# ─── Column contracts ────────────────────────────────────────────────────────
REQUIRED_COLS = [
    "Age", "Attrition", "Department", "JobSatisfaction",
    "MonthlyIncome", "OverTime", "YearsAtCompany", "WorkLifeBalance",
]

# Used if present (optional but enrich the model)
OPTIONAL_COLS = [
    "BusinessTravel", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
    "Gender", "JobInvolvement", "JobLevel", "JobRole", "MaritalStatus",
    "NumCompaniesWorked", "PerformanceRating", "RelationshipSatisfaction",
    "StockOptionLevel", "TotalWorkingYears", "TrainingTimesLastYear",
    "YearsInCurrentRole", "YearsSinceLastPromotion", "YearsWithCurrManager",
]

NUMERIC_REQUIRED = ["Age", "MonthlyIncome", "YearsAtCompany",
                    "JobSatisfaction", "WorkLifeBalance"]
# Numeric if present: a stray text value must not turn these into categories
NUMERIC_OPTIONAL = [
    "DailyRate", "DistanceFromHome", "Education", "EnvironmentSatisfaction",
    "HourlyRate", "JobInvolvement", "JobLevel", "MonthlyRate",
    "NumCompaniesWorked", "PercentSalaryHike", "PerformanceRating",
    "RelationshipSatisfaction", "StockOptionLevel", "TotalWorkingYears",
    "TrainingTimesLastYear", "YearsInCurrentRole", "YearsSinceLastPromotion",
    "YearsWithCurrManager",
]
DROP_ALWAYS = ["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"]
# Never used to score people.
SENSITIVE_COLS = ["Age", "Gender", "MaritalStatus"]

# ─── Shared settings (change them here only) ─────────────────────────────────
FLAG_SCORE = 40          # default: flag from this risk score (Medium tier starts here)
HIGH_SCORE = 70          # High tier starts at this score
LOW_PAY_QUANTILE = 0.25  # "low pay" = bottom quarter of monthly income
MIN_PER_CLASS = 20       # fewest leavers, and fewest stayers, needed to train
MODEL_C = 0.1            # regularisation strength of the logistic regression
FIRM_SHARE = 0.8         # a flag is "Firm" if this share of resampled models agree

# New inputs: used only if they pass the acceptance rule in model_trainer
RATE_COLS = ["DailyRate", "HourlyRate", "MonthlyRate"]               # left out
LOG_COLS = ["MonthlyIncome", "YearsAtCompany", "TotalWorkingYears"]  # log added

# Single source of truth for Yes/No-style columns (Attrition, OverTime)
_BINARY_MAP = {
    "yes": 1, "no": 0, "y": 1, "n": 0,
    "true": 1, "false": 0,
    "1": 1, "0": 0, "1.0": 1, "0.0": 0,
}


# ─── Helpers ─────────────────────────────────────────────────────────────────
def _encode_binary(s: pd.Series, name: str, strict: bool = True) -> pd.Series:
    """
    Map Yes/No/True/False/1/0 (any case, any whitespace) to float 0.0/1.0.
    Missing stays NaN. Unrecognised values raise (strict) or become NaN.
    """
    def conv(v):
        if pd.isna(v):
            return np.nan
        if isinstance(v, (bool, np.bool_)):
            return float(v)
        return _BINARY_MAP.get(str(v).strip().lower(), np.nan)

    out = pd.to_numeric(s.map(conv), errors="coerce")
    invalid = out.isna() & s.notna()
    if strict and invalid.any():
        bad = sorted(set(s[invalid].astype(str)))[:5]
        raise ValueError(
            f"Invalid {name} values: {bad}. Accepted: Yes/No, 1/0, True/False."
        )
    return out


def _rows(mask: pd.Series, limit: int = 5) -> str:
    """CSV line numbers (header = line 1) of the first few offending rows."""
    idx = [int(i) + 2 for i in mask[mask].index[:limit]]
    more = "…" if mask.sum() > limit else ""
    return f"{idx}{more}"


def _r(x, nd: int = 1):
    return None if pd.isna(x) else round(float(x), nd)


# ─── Load + validate ─────────────────────────────────────────────────────────
def load_and_validate(
    uploaded_file, strict_missing: bool = True
) -> tuple[pd.DataFrame, list[str]]:
    """
    Load a CSV (Streamlit UploadedFile or path) and validate it.
    Returns (dataframe, list_of_warnings). Raises ValueError on blocking issues.
    """
    warns: list[str] = []

    # Streamlit reruns re-read the same buffer; rewind so it isn't empty.
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        raise ValueError(f"Could not read CSV: {e}") from e

    df.columns = df.columns.astype(str).str.strip()
    if df.empty:
        raise ValueError("The CSV contains no data rows.")
    dupes = df.columns[df.columns.duplicated()].unique().tolist()
    if dupes:
        raise ValueError(f"Duplicate column names after trimming spaces: {dupes}")

    missing = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    # ── Target ───────────────────────────────────────────────────────────────
    # NB: check nulls BEFORE any astype(str), which turns NaN into "nan".
    n_null = int(df["Attrition"].isna().sum())
    if n_null:
        raise ValueError(
            f"Attrition contains {n_null} missing values (rows "
            f"{_rows(df['Attrition'].isna())}). Please correct them before uploading."
        )
    target = _encode_binary(df["Attrition"], "Attrition")
    df["Attrition"] = df["Attrition"].astype(str).str.strip().str.lower()

    n_pos = int(target.sum())
    n_neg = len(target) - n_pos
    if min(n_pos, n_neg) < MIN_PER_CLASS:
        raise ValueError(
            f"Need at least {MIN_PER_CLASS} leavers (Yes) and {MIN_PER_CLASS} stayers (No) "
            f"to train; this file has {n_pos} and {n_neg}."
        )
    if len(df) < 100:
        warns.append(f"Only {len(df)} rows; results may not generalise.")

    # ── Types ────────────────────────────────────────────────────────────────
    for col in NUMERIC_REQUIRED + [c for c in NUMERIC_OPTIONAL if c in df.columns]:
        coerced = pd.to_numeric(df[col], errors="coerce")
        bad = coerced.isna() & df[col].notna()
        if bad.any():
            raise ValueError(
                f"'{col}' has {int(bad.sum())} non-numeric values "
                f"(e.g. {df.loc[bad, col].iloc[0]!r}, rows {_rows(bad)})."
            )
        df[col] = coerced
    _encode_binary(df["OverTime"], "OverTime")  # validation only

    # ── Ranges ───────────────────────────────────────────────────────────────
    bad_age = df["Age"] <= 0
    if bad_age.any():
        raise ValueError(f"Age must be positive (rows {_rows(bad_age)}).")
    for col in ("JobSatisfaction", "WorkLifeBalance"):
        out = ~df[col].between(1, 4) & df[col].notna()
        if out.any():
            warns.append(f"{col}: {int(out.sum())} values outside the usual 1–4 scale.")
    if (df["MonthlyIncome"] < 0).any():
        warns.append("MonthlyIncome has negative values.")

    # ── Cross-column consistency (moved here from feature engineering) ───────
    num = lambda c: pd.to_numeric(df[c], errors="coerce")  # noqa: E731
    if "TotalWorkingYears" in df.columns:
        bad = num("YearsAtCompany") > num("TotalWorkingYears")
        if bad.any():
            raise ValueError(
                f"YearsAtCompany exceeds TotalWorkingYears in {int(bad.sum())} rows "
                f"({_rows(bad)})."
            )
    if "YearsSinceLastPromotion" in df.columns:
        bad = num("YearsSinceLastPromotion") > num("YearsAtCompany")
        if bad.any():
            raise ValueError(
                f"YearsSinceLastPromotion exceeds YearsAtCompany in "
                f"{int(bad.sum())} rows ({_rows(bad)})."
            )

    # ── Missing values ───────────────────────────────────────────────────────
    nulls = df.isnull().sum()
    nulls = nulls[nulls > 0]
    if not nulls.empty:
        detail = "  \n".join(f"{c}: {n} missing values" for c, n in nulls.items())
        if strict_missing:
            raise ValueError(
                "Dataset contains missing values. Please handle them before "
                f"uploading.\n\n{detail}"
            )
        warns.append(f"Missing values will be imputed (median/mode):\n{detail}")

    absent = [c for c in OPTIONAL_COLS if c not in df.columns]
    if absent:
        warns.append(f"{len(absent)} optional columns not found; using fewer features.")

    return df, warns


# ─── Preprocess + feature engineering ────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list, list]:
    """
    Encode target, engineer features, split column types.
    Returns:
      - X: feature DataFrame (numeric + categorical; NOT yet imputed/scaled)
      - y: binary attrition Series (0/1, int)
      - numeric_cols / categorical_cols: feature names by type
    """
    df = df.copy()

    y = _encode_binary(df["Attrition"], "Attrition")
    if y.isna().any():
        raise ValueError("Attrition contains missing values.")
    y = y.astype(int)
    df = df.drop(columns=["Attrition"])
    df = df.drop(columns=[c for c in DROP_ALWAYS if c in df.columns])

    if "OverTime" in df.columns:
        df["OverTime"] = _encode_binary(df["OverTime"], "OverTime")

    # No engineered ratios: in cross-validation they added no accuracy, and the
    # What-If tab could not keep them in step with the sliders.

    # ── Column typing (dtype-agnostic: works on object, category, pandas 3 str)
    for c in df.select_dtypes(include="bool").columns:
        df[c] = df[c].astype(int)

    # Drop constant columns and ID-like text columns / stray index columns
    n = len(df)
    drop = [
        c for c in df.columns
        if df[c].nunique(dropna=True) <= 1
        or str(c).startswith("Unnamed")
        or (not pd.api.types.is_numeric_dtype(df[c]) and n > 1 and df[c].nunique() == n)
    ]
    df = df.drop(columns=drop)

    numeric_cols = [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c])]
    categorical_cols = [c for c in df.columns if c not in numeric_cols]

    numeric_cols = [c for c in numeric_cols if c not in SENSITIVE_COLS]
    categorical_cols = [c for c in categorical_cols if c not in SENSITIVE_COLS]

    return df, y, numeric_cols, categorical_cols


class LowPayFlags(BaseEstimator, TransformerMixin):
    """
    Adds LowPay and OverTime_x_LowPay from [MonthlyIncome, OverTime].
    Built inside the pipeline, so What-If changes update them automatically.
    """
    def fit(self, X, y=None):
        self.threshold_ = float(pd.to_numeric(X["MonthlyIncome"], errors="coerce").quantile(LOW_PAY_QUANTILE))
        return self

    def transform(self, X):
        low = (pd.to_numeric(X["MonthlyIncome"], errors="coerce") <= self.threshold_).astype(float)
        overtime = pd.to_numeric(X["OverTime"], errors="coerce").fillna(0)
        return np.column_stack([low, low * overtime])

    def get_feature_names_out(self, input_features=None):
        return np.array(["LowPay", "OverTime_x_LowPay"], dtype=object)


def _safe_log(X):
    return np.log1p(np.clip(X, 0, None))


def _log_names(transformer, names):
    return np.array([f"{n}_log" for n in names], dtype=object)


def build_preprocessor(
    numeric_cols: list, categorical_cols: list, log_cols: list | None = None
) -> ColumnTransformer:
    """
    ColumnTransformer with imputation inside the pipeline (no leakage):
    - Numeric: median impute -> StandardScaler
    - Categorical: most-frequent impute -> OneHotEncoder(handle_unknown='ignore')
    """
    try:  # sklearn >= 1.2
        ohe = OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse_output=False)
    except TypeError:  # older sklearn
        ohe = OneHotEncoder(handle_unknown="ignore", drop="if_binary", sparse=False)

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), numeric_cols),
            ("cat", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("ohe", ohe),
            ]), categorical_cols),
        ] + ([
            ("lowpay", Pipeline([
                ("flags", LowPayFlags()),
                ("scaler", StandardScaler()),
            ]), ["MonthlyIncome", "OverTime"]),
        ] if {"MonthlyIncome", "OverTime"} <= set(numeric_cols) else []) + ([
            ("log", Pipeline([
                ("impute", SimpleImputer(strategy="median")),
                ("log", FunctionTransformer(_safe_log, feature_names_out=_log_names)),
                ("scaler", StandardScaler()),
            ]), log_cols),
        ] if log_cols else []),
        remainder="drop",
        verbose_feature_names_out=False,
    )


def get_summary_stats(df: pd.DataFrame, y: pd.Series) -> dict:
    """Summary statistics for the Overview tab. Pass the X returned by preprocess()."""
    def mean_of(col):
        return _r(pd.to_numeric(df[col], errors="coerce").mean()) if col in df.columns else None

    overtime = None
    if "OverTime" in df.columns:
        ot = _encode_binary(df["OverTime"], "OverTime", strict=False)
        overtime = _r(ot.mean() * 100)

    return {
        "total_employees": len(df),
        "attrition_count": int(y.sum()),
        "attrition_rate": _r(y.mean() * 100) if len(y) else None,
        "avg_age": mean_of("Age"),
        "avg_tenure": mean_of("YearsAtCompany"),
        "avg_satisfaction": mean_of("JobSatisfaction"),
        "overtime_pct": overtime,
    }
