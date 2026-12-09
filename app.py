"""
app.py
======
Streamlit dashboard for the Employee Attrition & Wellness System.

Tabs:
  1. Overview       — KPI cards, attrition distribution charts
  2. Individual     — Per-employee risk score + SHAP waterfall
  3. What-If        — Retention actions for one employee or a group
  4. Cohort         — Department / age-group risk breakdown
  5. Wellness       — Rule-based segments, actions and follow-up list

Run:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import re
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
import hashlib
warnings.filterwarnings("ignore")

# ── Project modules ────────────────────────────────────────────────────────────
from data_loader import (
    load_and_validate, preprocess, get_summary_stats, FLAG_SCORE, HIGH_SCORE
)
from model_trainer import (
    train_attrition_model, train_wellness_model,
    compute_shap_values, predict_individual,
    apply_actions, predict_many, change_range,
    fairness_report, flag_confidence, flag_metrics, risk_tiers, rank_actions, verdict, WHATIF_ACTIONS, DEFAULT_SIZE,
    validate_employee, relevant_inputs, CONSISTENCY_RULES,DEPENDENCIES
)


# ════════════════════════════════════════════════════════════════════════════════
# Page config
# ════════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="HR Attrition & Wellness",
    page_icon="👥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ── Styling ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f8f9fa;
        border-radius: 12px;
        padding: 20px;
        border-left: 4px solid #7F77DD;
        margin-bottom: 8px;
    }
    .risk-badge {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 20px;
        font-weight: 600;
        font-size: 14px;
    }
    .section-title {
        font-size: 20px;
        font-weight: 600;
        margin: 24px 0 12px;
        color: #1a1a2e;
    }
    .recommendation-card {
        color: #333;
        background: #f0faf5;
        border-left: 3px solid #1D9E75;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin: 6px 0;
    }
    div[data-testid="stTab"] button {
        font-size: 15px;
        font-weight: 500;
    }
</style>
""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════════════════════════
# Session state helpers
# ════════════════════════════════════════════════════════════════════════════════
def init_state():
    defaults = {
        "df_raw": None,
        "df_clean": None,
        "y": None,
        "X_transformed": None,
        "preprocessor": None,
        "feature_names": None,
        "numeric_cols": None,
        "categorical_cols": None,
        "attrition_results": None,
        "wellness_results": None,
        "shap_vals": None,
        "shap_sample": None,
        "trained": False,
        "data_warnings": [],
        "data_signature": None,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()


# ════════════════════════════════════════════════════════════════════════════════
# Sidebar — upload + train
# ════════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.image("https://img.icons8.com/color/64/000000/conference-call.png", width=48)
    st.title("HR Analytics")
    st.markdown("---")

    uploaded_file = st.file_uploader(
        "Upload your HR CSV",
        type=["csv"],
        help="Must include: Age, Attrition, Department, JobSatisfaction, MonthlyIncome, OverTime, YearsAtCompany, WorkLifeBalance"
    )

    # Results belong to one file: hide them if the file changes or is removed
    file_signature = (
        hashlib.sha256(uploaded_file.getvalue()).hexdigest() if uploaded_file else None
    )
    if st.session_state.trained and file_signature != st.session_state.data_signature:
        st.session_state.trained = False
        st.info("The data file changed. Click Train Models to see new results.")

    # A session that stays open across a code update can hold old-format results
    if st.session_state.trained and "comparison" not in st.session_state.attrition_results:
        st.session_state.trained = False
        st.info("The app was updated. Click Train Models again.")

    currency = st.selectbox("Currency", ["₹", "$", "€", "£"])
    flag_score = st.slider(
        "Flag employees from score", 20, 60, FLAG_SCORE, step=5,
        help="Lower catches more leavers but gives more false alarms. No retraining needed."
    )


    train_button = st.button("🚀 Train Models", type="primary", use_container_width=True)

    if st.session_state.trained:
        st.success("✅ Models ready")
        for w in st.session_state.data_warnings:
            st.warning(w)
        res = st.session_state.attrition_results
        if res:
            st.metric("Ranking accuracy (AUC)", f"{res['cv_auc_mean']} ± {res['cv_auc_std']}")

    st.markdown("---")
    st.markdown("""
    **Required columns:**
    `Age`, `Attrition`, `Department`, `JobSatisfaction`,
    `MonthlyIncome`, `OverTime`, `YearsAtCompany`, `WorkLifeBalance`

    **Attrition values:** `Yes`/`No` or `1`/`0`
    """)


# ════════════════════════════════════════════════════════════════════════════════
# Data loading + training pipeline
# ════════════════════════════════════════════════════════════════════════════════
if uploaded_file and train_button:
    with st.spinner("Loading and validating data..."):
        
        try:
            df_raw, warnings_list = load_and_validate(uploaded_file)
            st.session_state.df_raw = df_raw

            st.session_state.data_warnings = warnings_list

        except ValueError as e:
            st.error(f"**Data validation failed:** {e}")
            st.stop()

    with st.spinner("Training and checking the attrition model..."):
        df_clean, y, numeric_cols, categorical_cols = preprocess(df_raw)
        attrition_results = train_attrition_model(df_clean, y, numeric_cols, categorical_cols)
        preprocessor = attrition_results["preprocessor"]
        X_transformed = attrition_results["X_transformed"]
        feature_names = attrition_results["feature_names"]
        numeric_cols = attrition_results["numeric_cols"]

        st.session_state.df_clean = df_clean
        st.session_state.y = y
        st.session_state.X_transformed = X_transformed
        st.session_state.preprocessor = preprocessor
        st.session_state.feature_names = feature_names
        st.session_state.numeric_cols = numeric_cols
        st.session_state.categorical_cols = categorical_cols
        st.session_state.attrition_results = attrition_results

    with st.spinner("Computing SHAP values (this may take 30s)..."):
        shap_vals, shap_sample, _ = compute_shap_values(
            attrition_results["model"], X_transformed, feature_names
        )                                                                         # returns shap values array, sample of X used for shap, and expected value
        st.session_state.shap_vals = shap_vals
        st.session_state.shap_sample = shap_sample

    with st.spinner("Building wellness segments..."):
        wellness_results = train_wellness_model(df_raw)
        st.session_state.wellness_results = wellness_results

    for key in [k for k in st.session_state if str(k).startswith(("risk_", "manual_"))]:
        del st.session_state[key]
    st.session_state.data_signature = file_signature
    st.session_state.trained = True
    st.rerun()


# ════════════════════════════════════════════════════════════════════════════════
# Landing / not yet trained
# ════════════════════════════════════════════════════════════════════════════════
if not st.session_state.trained:
    st.title("👥 Employee Attrition & Wellness System")
    st.markdown("""
    ### How to get started
    1. **Upload your HR CSV** in the sidebar
    2. Click **Train Models**
    3. Explore all 5 tabs

    ---
    ### What this system does

    | Feature | Description |
    |---|---|
    | 🎯 Individual Risk Scoring | Risk score and tier per employee |
    | 🔄 What-If Simulation | Test retention actions on one employee or a group |
    | 📊 Cohort Analysis | Risk breakdown by department, age group, job role |
    | 💡 Wellness Recommendations | Employee segments mapped to HR actions, with a follow-up list |
    | 🔍 SHAP Explainability | Feature-level explanation for every prediction |

    ### Minimum required CSV columns
    `Age`, `Attrition` (Yes/No or 1/0), `Department`, `JobSatisfaction` (1-4),
    `MonthlyIncome`, `OverTime` (Yes/No), `YearsAtCompany`, `WorkLifeBalance` (1-4)

    > **Tip:** The IBM HR Analytics dataset works out of the box.
    > Download from [Kaggle](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset)
    """)
    st.stop()


# ════════════════════════════════════════════════════════════════════════════════
# Load state
# ════════════════════════════════════════════════════════════════════════════════
df_raw = st.session_state.df_raw
df_clean = st.session_state.df_clean
y = st.session_state.y
X_transformed = st.session_state.X_transformed
preprocessor = st.session_state.preprocessor
feature_names = st.session_state.feature_names
numeric_cols = st.session_state.numeric_cols
categorical_cols = st.session_state.categorical_cols
attrition_results = st.session_state.attrition_results
wellness_results = st.session_state.wellness_results
shap_vals = st.session_state.shap_vals
shap_sample = st.session_state.shap_sample

stats = get_summary_stats(df_clean, y)

# ════════════════════════════════════════════════════════════════════════════════
# TABS
# ════════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5,tab6 = st.tabs([
    "📊 Overview",
    "🎯 Individual Risk",
    "🔄 What-If Simulation",
    "👥 Cohort Analysis",
    "💡 Wellness",
    "🧮 Manual Prediction"
])


# ──────────────────────────────────────────────────────────────────────────────
# TAB 1: OVERVIEW
# ──────────────────────────────────────────────────────────────────────────────
with tab1:
    st.header("Workforce Overview")

    # KPI row
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Employees", stats["total_employees"])
    c2.metric("Attrition Count", stats["attrition_count"])
    c3.metric("Attrition Rate", f"{stats['attrition_rate']}%")
    c4.metric("Avg Age", stats["avg_age"] or "N/A")
    c5.metric("Avg Tenure (yrs)", stats["avg_tenure"] or "N/A")

    c6, c7 = st.columns(2)
    if stats["avg_satisfaction"]:
        c6.metric("Avg Job Satisfaction", f"{stats['avg_satisfaction']} / 4")
    if stats["overtime_pct"] is not None:
        c7.metric("Overtime Rate", f"{stats['overtime_pct']}%")

    st.markdown("---")
    col1, col2 = st.columns(2)

    # Attrition pie
    with col1:
        counts = y.value_counts().reset_index()
        counts.columns = ["Attrition", "Count"]
        counts["Label"] = counts["Attrition"].map({1: "Left", 0: "Stayed"})
        fig_pie = px.pie(
            counts, values="Count", names="Label",
            color="Label",
            color_discrete_map={"Left": "#E24B4A", "Stayed": "#1D9E75"},
            title="Attrition Distribution"
        )
        fig_pie.update_traces(textinfo="percent+label", hole=0.4)
        st.plotly_chart(fig_pie, use_container_width=True)

    # Department attrition rate
    with col2:
        if "Department" in df_raw.columns:
            dept_df = df_raw.copy()
            dept_df["Attrition_bin"] = y
            dept_rate = (
                dept_df.groupby("Department")["Attrition_bin"]
                .agg(["sum", "count"])
                .reset_index()
            )
            dept_rate["rate"] = dept_rate["sum"] / dept_rate["count"] * 100
            dept_rate.columns = ["Department", "Left", "Total", "Attrition Rate %"]
            fig_dept = px.bar(
                dept_rate.sort_values("Attrition Rate %", ascending=True),
                x="Attrition Rate %", y="Department", orientation="h",
                color="Attrition Rate %",
                color_continuous_scale=["#1D9E75", "#EF9F27", "#E24B4A"],
                title="Attrition Rate by Department"
            )
            st.plotly_chart(fig_dept, use_container_width=True)

    col3, col4 = st.columns(2)

    # Age distribution
    with col3:
        if "Age" in df_clean.columns:
            fig_age = px.histogram(
                df_clean.assign(Attrition=y.map({1: "Left", 0: "Stayed"})),
                x="Age", color="Attrition",
                color_discrete_map={"Left": "#E24B4A", "Stayed": "#1D9E75"},
                barmode="overlay", opacity=0.7,
                title="Age Distribution by Attrition"
            )
            st.plotly_chart(fig_age, use_container_width=True)

    # Income distribution
    with col4:
        if "MonthlyIncome" in df_clean.columns:
            fig_inc = px.box(
                df_clean.assign(Attrition=y.map({1: "Left", 0: "Stayed"})),
                x="Attrition", y="MonthlyIncome", color="Attrition",
                color_discrete_map={"Left": "#E24B4A", "Stayed": "#1D9E75"},
                title="Monthly Income by Attrition"
            )
            st.plotly_chart(fig_inc, use_container_width=True)

    # Model performance
    st.markdown("---")
    st.subheader("Model Performance")
    st.caption("Cross-validated: each employee is judged by a model that never saw them.")
    m1, m2, m3, m4 = st.columns(4)
    flags = flag_metrics(y, attrition_results["oof_prob"], flag_score)
    m1.metric("Ranking accuracy (AUC)", f"{attrition_results['cv_auc_mean']:.3f} ± {attrition_results['cv_auc_std']:.3f}")
    m2.metric("Avg Precision", f"{attrition_results['avg_precision']:.3f}")
    m3.metric("Leavers caught", f"{flags['recall'] * 100:.0f}%")
    m4.metric("Flags that were right", f"{flags['precision'] * 100:.0f}%")

    
    # Acceptance check
    st.markdown("**Model check:** new inputs are used only if AUC and Brier are no worse on the same test folds.")
    st.dataframe(attrition_results["comparison"], use_container_width=True, hide_index=True)
    if not attrition_results["new_inputs_accepted"]:
        st.info("The new inputs did not pass on this data, so the previous inputs are in use.")

    # Confusion Matrix
    st.markdown("---")
    st.subheader("Confusion Matrix")

    cm = flags["confusion_matrix"]

    fig_cm = px.imshow(
        cm,
        labels=dict(
            x="Predicted",
            y="Actual",
            color="Count"
        ),
        x=["Stayed", "Left"],
        y=["Stayed", "Left"],
        text_auto=True,
        color_continuous_scale="Blues",
        title=f"Flagged (score {flag_score} or more) vs what happened"
    )

    fig_cm.update_layout(
        height=500,
        margin=dict(l=20, r=20, t=50, b=20)
    )

    st.plotly_chart(
        fig_cm,
        use_container_width=True
    )

    # Fairness check
    st.markdown("---")
    st.subheader("Fairness Check")
    st.caption(
        "Age, gender and marital status are NOT used to score anyone. Other fields "
        "can still stand in for them, so compare the groups below."
    )
    fairness = fairness_report(df_raw, y, attrition_results["oof_prob"], flag_score)
    if fairness.empty:
        st.info("The data has no groups large enough to compare.")
    else:
        st.dataframe(fairness, use_container_width=True, hide_index=True)


# ──────────────────────────────────────────────────────────────────────────────
# TAB 2: INDIVIDUAL RISK
# ──────────────────────────────────────────────────────────────────────────────
def reset_risk_filters():
    """Runs before the page redraws, so widgets pick up the cleared values."""
    for key in [k for k in st.session_state if str(k).startswith("risk_")]:
        del st.session_state[key]
    st.session_state["risk_reset_count"] = st.session_state.get("risk_reset_count", 0) + 1


with tab2:
    st.header("Individual Employee Risk Scoring")
    st.caption(
        "A risk score ranks who resembles past leavers. It is not the chance of "
        "leaving within any time period."
    )

    # Score ALL employees
    all_probs = attrition_results["model"].predict_proba(X_transformed)[:, 1]
    scored_df = df_raw.copy()
    scored_df.insert(0, "Employee Index", np.arange(len(df_raw)))
    scored_df["Risk_Score"] = np.round(all_probs * 100, 1)
    scored_df["Risk_Tier"] = risk_tiers(all_probs, flag_score)
    scored_df["Flag_Confidence"] = flag_confidence(
        attrition_results["bootstrap"], X_transformed, all_probs, flag_score
    )

    # ── Filters ───────────────────────────────────────────────────────────────
    # A new suffix after each reset gives fresh, empty widgets
    n = st.session_state.get("risk_reset_count", 0)
    include_left = st.checkbox("Include employees who have left", key=f"risk_left_{n}")
    scored_df["Status"] = np.where(y.values == 1, "Left", "Current")
    if not include_left:
        scored_df = scored_df[scored_df["Status"] == "Current"]
    id_cols = ["Employee Index", "EmployeeNumber"]
    categories = [
        c for c in scored_df.columns
        if c not in ("Attrition", "Status", "Risk_Score", "Risk_Tier")
        and scored_df[c].nunique() > 1
    ]

    f1, f2, f3 = st.columns([1, 2, 1])
    category = f1.selectbox("Filter by", categories, key=f"risk_category_{n}")
    column = scored_df[category]

    value_mask = pd.Series(True, index=scored_df.index)
    many_numbers = (
        pd.api.types.is_numeric_dtype(column)
        and column.nunique() > 60
        and category not in id_cols
    )
    if many_numbers:   # e.g. MonthlyIncome: a range is easier than a long list
        lowest, highest = column.min().item(), column.max().item()
        low, high = f2.slider(
            f"{category} range", lowest, highest, (lowest, highest),
            key=f"risk_range_{category}_{n}"
        )
        value_mask = column.between(low, high)
    else:
        values = f2.multiselect(
            f"Search and select {category}",
            sorted(column.dropna().unique().tolist()),
            placeholder="Type to search (empty = all)",
            key=f"risk_values_{category}_{n}"
        )
        if values:
            value_mask = column.isin(values)

    tiers = f3.multiselect(
        "Risk Tier", ["High Risk", "Medium Risk", "Low Risk"],
        placeholder="All tiers", key=f"risk_tiers_{n}"
    )
    tier_mask = scored_df["Risk_Tier"].isin(tiers) if tiers else True

    st.button("↺ Reset filters", on_click=reset_risk_filters)

    filtered = scored_df[value_mask & tier_mask].sort_values("Risk_Score", ascending=False)

    # ── Summary and list ──────────────────────────────────────────────────────
    s1, s2, s3, s4, s5 = st.columns(5)
    s1.metric("Employees", len(filtered))
    s2.metric("High Risk", int((filtered["Risk_Tier"] == "High Risk").sum()))
    s3.metric("Medium Risk", int((filtered["Risk_Tier"] == "Medium Risk").sum()))
    s4.metric("Low Risk", int((filtered["Risk_Tier"] == "Low Risk").sum()))
    s5.metric("Average Risk", f"{filtered['Risk_Score'].mean():.1f}" if len(filtered) else "N/A")

    st.caption(
        f"Flagged (score {flag_score} or more): "
        f"{int((filtered['Flag_Confidence'] == 'Firm').sum())} firm, "
        f"{int((filtered['Flag_Confidence'] == 'Borderline').sum())} borderline. "
        "Firm means at least 8 in 10 resampled models agree."
    )

    if filtered.empty:
        st.warning("No employees match these filters. Change a filter or reset.")
    else:
        filtered["Actual Outcome"] = np.where(
            y.values[filtered["Employee Index"].to_numpy()] == 1, "Left", "Stayed"
        )
        show_cols = ["Employee Index", "Age", "Department", "JobSatisfaction",
                     "MonthlyIncome", "OverTime", "YearsAtCompany"]
        if category not in show_cols + ["Flag_Confidence"]:
            show_cols.append(category)
        show_cols = [c for c in show_cols if c in filtered.columns] + ["Risk_Score", "Risk_Tier", "Flag_Confidence", "Actual Outcome"]
        if include_left:
            show_cols.append("Status")

        st.dataframe(filtered[show_cols], use_container_width=True, hide_index=True)
        st.download_button(
            "Download this list (CSV)",
            filtered[show_cols].to_csv(index=False),
            file_name="employee_risk.csv",
            mime="text/csv"
        )

# ──────────────────────────────────────────────────────────────────────────────
# TAB 3: WHAT-IF SIMULATION
# ──────────────────────────────────────────────────────────────────────────────
with tab3:
    st.header("What-If Simulator")

    model = attrition_results["model"]
    bootstrap = attrition_results["bootstrap"]
    current = df_clean[y.values == 0]   # people who have not left

    # ── 1. Who ────────────────────────────────────────────────────────────────
    groups = {"One employee": None, "All current employees": current}
    for key, p in wellness_results["profiles"].items():
        members = current[wellness_results["segments"][y.values == 0] == key]
        groups[f"Segment: {p['label']}"] = members
    if "Department" in current:
        for dept in sorted(current["Department"].dropna().unique()):
            groups[f"Department: {dept}"] = current[current["Department"] == dept]

    who = st.selectbox("1. Who?", list(groups))
    single = who == "One employee"

    if single:
        emp_idx = st.number_input(
            "Employee row index (0-based)",
            min_value=0, max_value=len(df_clean) - 1,
            value=int(current.index[0]), key="whatif_emp"
        )
        target = df_clean.iloc[[emp_idx]]
        if y.iloc[emp_idx] == 1:
            st.warning("This employee has already left. For review only.")
    else:
        target = groups[who]
        st.caption(f"{len(target)} current employees")

    ranking = rank_actions(model, bootstrap, preprocessor, target) if len(target) else pd.DataFrame()

    if ranking.empty:
        st.info("No action applies to this selection.")
    else:
        # ── 2. What helps ─────────────────────────────────────────────────────
        st.subheader("2. What helps most?")
        st.dataframe(ranking.drop(columns="key"), use_container_width=True, hide_index=True)
        st.caption("Each action on its own: 10% raise, or +1 point on a 1–4 scale.")

        # ── 3. Try a plan ─────────────────────────────────────────────────────
        st.subheader("3. Try a plan")
        picked = st.multiselect(
            "Actions", list(ranking["key"]),
            format_func=lambda k: WHATIF_ACTIONS[k][0]
        )
        plan = {k: DEFAULT_SIZE[k] for k in picked}
        if "raise_pct" in plan:
            plan["raise_pct"] = st.slider("Pay raise (%)", 5, 50, 10, step=5)

        if plan:
            modified = apply_actions(target, plan)
            before = predict_many(model, preprocessor, target).mean()
            after = predict_many(model, preprocessor, modified).mean()
            low, high = change_range(bootstrap, preprocessor, target, modified)

            r1, r2, r3 = st.columns(3)
            r1.metric("Risk score now", f"{before * 100:.1f}")
            r2.metric("Risk score after", f"{after * 100:.1f}")
            r3.metric("Change (points)", f"{(after - before) * 100:+.1f}")
            st.write(
                f"**{verdict(low, high)}.** Likely range: "
                f"{low * 100:+.1f} to {high * 100:+.1f} points."
            )
            if not single:
                st.write(
                    f"Expected leavers (no set time period): **{before * len(target):.1f} → {after * len(target):.1f}**"
                )
            if "raise_pct" in plan:
                extra = (modified["MonthlyIncome"] - target["MonthlyIncome"]).sum() * 12
                st.write(f"Extra salary per year: **{currency}{extra:,.0f}**")
                if modified["MonthlyIncome"].max() > df_clean["MonthlyIncome"].max():
                    st.warning("Some new salaries are above anything in the data.")

        st.caption(
            "These are patterns in past data, not proof of cause. "
            "Test an action on a small group first."
        )


# ──────────────────────────────────────────────────────────────────────────────
# TAB 4: COHORT ANALYSIS
# ──────────────────────────────────────────────────────────────────────────────
with tab4:
    st.header("Cohort Risk Analysis")

    all_probs = attrition_results["model"].predict_proba(X_transformed)[:, 1]

    cohort_source = df_raw.copy()
    # Blank for leavers, so counts and average risk cover current staff only
    cohort_source["Risk_Score"] = np.where(y.values == 0, all_probs, np.nan)
    cohort_source["Attrition_Actual"] = y.values

    group_col = st.selectbox(
        "Analyze by",
        [
            c for c in [
                "Department",
                "JobRole",
                "Gender",
                "MaritalStatus",
                "BusinessTravel",
                "Education",
                "JobLevel"
            ]
            if c in cohort_source.columns
        ]
    )

    cohort_df = (
        cohort_source
        .groupby(group_col)
        .agg(
            Current_Employees=("Risk_Score", "count"),
            Mean_Risk=("Risk_Score", "mean"),
            Attrition=("Attrition_Actual", "mean")
        )
        .reset_index()
    )

    cohort_df["Mean_Risk_Score"] = (
        cohort_df["Mean_Risk"] * 100
    ).round(1)

    cohort_df["Attrition_%"] = (
        cohort_df["Attrition"] * 100
    ).round(1)

    # Main visualization
    fig = px.bar(
        cohort_df.sort_values(
            "Mean_Risk_Score",
            ascending=False
        ),
        x=group_col,
        y="Mean_Risk_Score",
        text="Mean_Risk_Score",
        color="Mean_Risk_Score",
        color_continuous_scale=[
            "#1D9E75",
            "#EF9F27",
            "#E24B4A"
        ],
        title=f"Average Risk of Current Employees by {group_col}"
    )

    fig.update_layout(
        height=450,
        xaxis_title="",
        yaxis_title="Risk score",
        coloraxis_showscale=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.markdown("---")

    st.subheader("Cohort Summary")
    st.caption("Risk and head-count: current employees. Attrition %: everyone in the data.")

    st.dataframe(
        cohort_df[
            [
                group_col,
                "Current_Employees",
                "Mean_Risk_Score",
                "Attrition_%"
            ]
        ].sort_values(
            "Mean_Risk_Score",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )


# ──────────────────────────────────────────────────────────────────────────────
# TAB 5: WELLNESS
# ──────────────────────────────────────────────────────────────────────────────
with tab5:
    st.header("Wellness Segments & Actions")
    st.caption(
        "Each employee is placed in the first rule they match, in priority order."
    )

    segments = wellness_results["segments"]
    profiles = wellness_results["profiles"]

    wellness_df = df_raw.copy()
    wellness_df["Segment_Key"] = segments
    wellness_df["Risk_Score"] = np.round(
        attrition_results["model"].predict_proba(X_transformed)[:, 1] * 100, 1
    )
    wellness_df["Left"] = y.values

    # Summary table: head-count and risk are current staff, attrition is history
    summary = []
    for key, p in profiles.items():
        everyone = wellness_df[wellness_df["Segment_Key"] == key]
        members = everyone[everyone["Left"] == 0]
        summary.append({
            "Priority": p["priority"],
            "Segment": f"{p['icon']} {p['label']}",
            "Rule": p["rule"],
            "Current Employees": len(members),
            "Past Attrition %": round(everyone["Left"].mean() * 100, 1),
            "Avg Current Risk Score": round(members["Risk_Score"].mean(), 1),
        })
    st.dataframe(pd.DataFrame(summary), use_container_width=True, hide_index=True)
    st.caption(f"Company-wide past attrition: {y.mean() * 100:.1f}%")

    # Actions per segment
    st.subheader("Recommended HR Actions")
    for key, p in profiles.items():
        members = wellness_df[(wellness_df["Segment_Key"] == key) & (wellness_df["Left"] == 0)]
        if members.empty:
            continue
        overtime_share = (
            members["OverTime"].astype(str).str.strip().str.lower()
            .isin(["yes", "y", "true", "1", "1.0"]).mean()
        )
        with st.expander(
            f"{p['icon']} {p['label']} ({len(members)} current employees)",
            expanded=p["priority"] <= 2
        ):
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Satisfaction", f"{members['JobSatisfaction'].mean():.2f}/4")
            m2.metric("Work-Life", f"{members['WorkLifeBalance'].mean():.2f}/4")
            m3.metric("Income", f"{currency}{members['MonthlyIncome'].mean():,.0f}")
            m4.metric("Overtime", f"{overtime_share * 100:.0f}%")
            for rec in p["recommendations"]:
                st.markdown(
                    f'<div class="recommendation-card">✓ {rec}</div>',
                    unsafe_allow_html=True
                )

    # Follow-up list: current employees in a flagged segment
    st.subheader("Follow-up List")
    follow = wellness_df[(wellness_df["Left"] == 0) & (wellness_df["Segment_Key"] != "healthy")].copy()
    follow["Priority"] = follow["Segment_Key"].map({k: p["priority"] for k, p in profiles.items()})
    follow["Segment"] = follow["Segment_Key"].map({k: p["label"] for k, p in profiles.items()})
    follow = follow.sort_values(["Priority", "Risk_Score"], ascending=[True, False])
    cols_follow = [c for c in [
        "EmployeeNumber", "Department", "JobRole", "Segment", "Priority", "Risk_Score"
    ] if c in follow.columns]
    st.write(f"{len(follow)} current employees, highest priority and risk first.")
    st.dataframe(follow[cols_follow].head(50), use_container_width=True)
    st.download_button(
        "Download full list (CSV)",
        follow[cols_follow].to_csv(index_label="Row"),
        file_name="wellness_follow_up.csv",
        mime="text/csv"
    )
# TAB 6: MANUAL PREDICTION
# ──────────────────────────────────────────────────────────────────────────────
_SAT = {1: "1 – Low", 2: "2 – Medium", 3: "3 – High", 4: "4 – Very High"}
SCALE_LABELS = {
    "Education": {1: "1 – Below College", 2: "2 – College", 3: "3 – Bachelor",
                  4: "4 – Master", 5: "5 – Doctor"},
    "EnvironmentSatisfaction": _SAT,
    "JobSatisfaction": _SAT,
    "JobInvolvement": _SAT,
    "RelationshipSatisfaction": _SAT,
    "WorkLifeBalance": {1: "1 – Bad", 2: "2 – Good", 3: "3 – Better", 4: "4 – Best"},
    "PerformanceRating": {1: "1 – Low", 2: "2 – Good", 3: "3 – Excellent",
                          4: "4 – Outstanding"},
}
FIELD_HELP = {
    "OverTime": "Does the employee regularly work overtime?",
    "JobRole": "Only roles that exist in the chosen department.",
    "JobLevel": "Only levels that exist for the chosen job role.",
    "YearsSinceLastPromotion": "0 means promoted this year. Cannot exceed years at company.",
    "StockOptionLevel": "0 = no stock options; higher = larger grant.",
    "TotalWorkingYears": "Whole career, including other employers.",
    "YearsInCurrentRole": "Cannot exceed years at company.",
    "YearsWithCurrManager": "Years reporting to the current manager. Cannot exceed years at company.",
    "DistanceFromHome": "Home-to-work distance, in the units used in your data.",
}
# Parents come before their children, so a choice filters the fields to its right
FORM_GROUPS = [
    ("💼 Role & pay", [
        "Department", "JobRole", "JobLevel", "MonthlyIncome", "OverTime",
        "BusinessTravel", "StockOptionLevel", "PercentSalaryHike",
        "DistanceFromHome", "DailyRate", "HourlyRate", "MonthlyRate"]),
    ("😊 Satisfaction & wellbeing", [
        "JobSatisfaction", "WorkLifeBalance", "EnvironmentSatisfaction",
        "RelationshipSatisfaction", "JobInvolvement", "PerformanceRating"]),
    ("📈 Experience & career history", [
        "TotalWorkingYears", "YearsAtCompany", "YearsInCurrentRole",
        "YearsSinceLastPromotion", "YearsWithCurrManager", "NumCompaniesWorked",
        "TrainingTimesLastYear", "Education", "EducationField"]),
]
# Cross-filters that apply to this data
DEPS = [(p, c) for p, c in DEPENDENCIES if p in df_clean.columns and c in df_clean.columns]


def _is_binary(s):
    return s.nunique() <= 2 and set(s.dropna().unique()) <= {0, 1}


def _is_ordinal(s):
    v = s.dropna()
    return v.nunique() <= 6 and bool((v % 1 == 0).all())


def typical_value(col, data=None):
    """Median / most common value (in `data`, default all rows), typed for the model."""
    data = df_clean if data is None else data
    kind, s = df_clean[col], data[col]
    if col in categorical_cols:
        return str(s.mode().iloc[0])
    if _is_binary(kind) or _is_ordinal(kind):
        return int(round(float(s.mode().iloc[0])))
    if bool((kind % 1 == 0).all()):
        return int(round(float(s.median())))
    return float(s.median())


def rows_for(col, values):
    """Rows that match what has been chosen for this field's parents."""
    data, suffix = df_clean, ""
    for parent, child in DEPS:
        if child == col and parent in values:
            match = df_clean[df_clean[parent] == values[parent]]
            if len(match):
                data = match
                suffix += f"_{values[parent]}"
    return data, suffix


def manual_field(col, values):
    """
    One input widget, typed from the training data. Choices are limited to the
    rows that match the parent fields already chosen (Department → JobRole →
    JobLevel). The parent's value is part of the widget key, so a new parent
    choice gives the child fresh choices and a sensible default.
    """
    data, suffix = rows_for(col, values)
    s = data[col]
    label = f"Monthly Income ({currency})" if col == "MonthlyIncome" \
        else re.sub(r"(?<=[a-z])(?=[A-Z])", " ", col)
    key = f"manual_in_{col}{suffix}"
    help_ = FIELD_HELP.get(col)
    default = typical_value(col, data)

    if col in categorical_cols:
        options = sorted(s.dropna().astype(str).unique())
        return st.selectbox(label, options, index=options.index(default),
                            key=key, help=help_)

    if _is_binary(df_clean[col]):   # Yes / No, encoded 1 / 0 like training
        pick = st.radio(label, ["No", "Yes"], index=default, horizontal=True,
                        key=key, help=help_)
        return 1 if pick == "Yes" else 0

    if _is_ordinal(df_clean[col]):  # 1–4 scales, levels
        options = sorted(int(x) for x in s.dropna().unique())
        labels = SCALE_LABELS.get(col, {})
        return st.selectbox(label, options, index=options.index(default),
                            format_func=lambda x: labels.get(x, str(x)),
                            key=key, help=help_)

    lo, hi = float(df_clean[col].min()), float(df_clean[col].max())
    floor = 0 if lo >= 0 else lo
    if isinstance(default, int):
        step = 100 if hi >= 5000 else 1
        return int(st.number_input(label, min_value=int(floor), value=default,
                                   step=step, key=key, help=help_))
    return float(st.number_input(label, min_value=float(floor), value=default,
                                 step=0.1, key=key, help=help_))


def reset_manual_form():
    for k in [k for k in st.session_state
              if str(k).startswith("manual_") and k != "manual_show_all"]:
        del st.session_state[k]


def result_card(title, value, color, sub):
    return (
        f'<div class="metric-card" style="border-left-color:{color}">'
        f'<div style="font-size:13px;color:#555">{title}</div>'
        f'<div style="font-size:32px;font-weight:700;color:{color};line-height:1.2">{value}</div>'
        f'<div style="font-size:13px;color:#555">{sub}</div></div>'
    )


with tab6:
    st.header("Manual Attrition Prediction")

    # Ask only for inputs with a reliable effect on the score
    model_cols = list(numeric_cols) + list(categorical_cols)
    relevant = relevant_inputs(
        attrition_results["bootstrap"], feature_names, numeric_cols, categorical_cols
    )
    show_all = st.checkbox(
        "Show every model input, including ones with no reliable effect",
        key="manual_show_all"
    )
    asked = model_cols if show_all else [c for c in model_cols if c in relevant]
    hidden = [c for c in model_cols if c not in asked]

    st.caption(
        "Enter one employee's details and score them with the trained model. "
        "Fields start at typical values (median or most common) from your data. "
        "Job role is limited to the chosen department, and job level to the chosen role. "
        "Age, gender and marital status are not asked because the model does not use them."
    )
    if hidden:
        st.caption(
            "Not asked, because they have no reliable effect on the score "
            f"(set to typical values): {', '.join(hidden)}."
        )

    sections, placed = [], set()
    for title, wanted in FORM_GROUPS:
        cols = [c for c in wanted if c in asked]
        placed.update(cols)
        if cols:
            sections.append((title, cols))
    rest = [c for c in asked if c not in placed]
    if rest:
        sections.append(("🧩 Other details", rest))

    # ── Fields (no st.form: each choice must update the fields that depend on it)
    values = {}
    for title, cols in sections:
        st.markdown(f"**{title}**")
        grid = st.columns(3)
        for i, col in enumerate(cols):
            with grid[i % 3]:
                values[col] = manual_field(col, values)

    errors, warns = validate_employee(values, df_clean, categorical_cols)
    for e in errors:
        st.error(e)

    b1, b2 = st.columns([3, 1])
    predict_clicked = b1.button(
        "🔮 Predict Attrition", type="primary", use_container_width=True,
        disabled=bool(errors)
    )
    b2.button("↺ Reset", on_click=reset_manual_form, use_container_width=True)

    if predict_clicked and not errors:
        full = dict(values)
        for c in hidden:
            full[c] = typical_value(c)
        # Hidden fields follow what was entered, so the row stays realistic
        for parent, child in DEPS:
            if parent in full and child in full:
                if child in hidden:
                    match = df_clean[df_clean[parent] == full[parent]]
                    if len(match):
                        full[child] = typical_value(child, match)
                if parent in hidden:
                    match = df_clean[df_clean[child] == full[child]]
                    if len(match):
                        full[parent] = typical_value(parent, match)
        for small, big in CONSISTENCY_RULES:
            if small in full and big in full:
                if small in hidden:
                    full[small] = min(full[small], full[big])
                if big in hidden:
                    full[big] = max(full[big], full[small])
        st.session_state["manual_inputs"] = {
            "values": full, "entered": dict(values), "warns": warns
        }

    # ── Score + show (kept across reruns; follows the sidebar flag score) ─────
    saved = st.session_state.get("manual_inputs")
    if saved:
        try:
            out = predict_individual(
                attrition_results["model"], preprocessor, saved["values"],
                numeric_cols, categorical_cols, flag_score, template=df_clean
            )
        except Exception as e:
            st.session_state.pop("manual_inputs", None)
            st.error(f"Could not score this employee: {e}")
            out = None

        if out:
            prob, tier, color = out["probability"], out["risk_tier"], out["tier_color"]
            flagged = out["prediction"] == "Yes"

            st.markdown("---")
            st.subheader("Result")
            if saved["entered"] != values:
                st.info("The inputs changed since this prediction. Click Predict Attrition to update it.")
            for w in saved["warns"]:
                st.warning(w)

            c1, c2, c3 = st.columns(3)
            c1.markdown(
                result_card("Attrition Prediction", out["prediction"],
                            "#E24B4A" if flagged else "#1D9E75",
                            "Flagged as a likely leaver" if flagged else "Not flagged"),
                unsafe_allow_html=True,
            )
            c2.markdown(
                result_card("Attrition Risk Score", f"{prob * 100:.1f}%", color,
                            f"Flag threshold: {flag_score}%"),
                unsafe_allow_html=True,
            )
            c3.markdown(
                result_card("Risk Category", tier.replace(" Risk", ""), color,
                            f"Medium from {flag_score}%, High from {HIGH_SCORE}%"),
                unsafe_allow_html=True,
            )

            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(prob * 100, 1),
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": color},
                    "steps": [
                        {"range": [0, flag_score], "color": "#d7f0e6"},
                        {"range": [flag_score, HIGH_SCORE], "color": "#fbeacb"},
                        {"range": [HIGH_SCORE, 100], "color": "#f8d3d2"},
                    ],
                },
            ))
            fig_g.update_layout(height=260, margin=dict(l=30, r=30, t=20, b=10))
            st.plotly_chart(fig_g, use_container_width=True)

            st.caption(
                "The score ranks how closely this employee resembles past leavers. It is "
                "not the chance of leaving within any time period. Change the flag score "
                "in the sidebar to move the thresholds."
            )

            with st.expander("Inputs used for this prediction"):
                def shown(c, v):
                    if c not in categorical_cols and _is_binary(df_clean[c]):
                        return "Yes" if v == 1 else "No"
                    return str(v)

                st.dataframe(
                    pd.DataFrame({
                        "Field": list(saved["values"]),
                        "Value": [shown(c, v) for c, v in saved["values"].items()],
                        "Source": [
                            "Entered" if c in saved["entered"] else "Typical value"
                            for c in saved["values"]
                        ],
                    }),
                    use_container_width=True, hide_index=True,
                )
