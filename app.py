"""
LendingClub Loan Performance Analytics Dashboard
==================================================

An interactive Streamlit dashboard for exploring borrower risk, loan
characteristics, and repayment behavior in the LendingClub loan dataset.

Business questions answered:
    1. Which borrower profiles have the highest repayment success?
    2. Which borrower / loan characteristics are associated with higher
       default risk?
    3. How do loan characteristics (grade, amount, purpose, interest rate,
       term, etc.) influence repayment outcomes?

Author: Data Analytics Team
"""

import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="LendingClub Loan Performance Dashboard",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = "loans_2007_to_2018Q4.xlsx"

# Loan statuses that represent a "bad" / defaulted outcome
DEFAULT_STATUSES = [
    "Charged Off",
    "Default",
    "Does not meet the credit policy. Status:Charged Off",
]

# Loan statuses that represent a fully repaid, "good" outcome
FULLY_PAID_STATUSES = [
    "Fully Paid",
    "Does not meet the credit policy. Status:Fully Paid",
]

# Loan statuses considered still "open" (not yet resolved) - excluded from
# default-rate denominators to avoid understating risk on immature loans
OPEN_STATUSES = [
    "Current",
    "In Grace Period",
    "Issued",
    "Late (16-30 days)",
    "Late (31-120 days)",
]

PRIMARY_COLOR = "#1f4e8c"
RISK_COLOR = "#c0392b"
SAFE_COLOR = "#1e8449"
NEUTRAL_COLOR = "#7f8c8d"


# --------------------------------------------------------------------------
# 1. DATA LOADING & PREPROCESSING
# --------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading loan data...")
def load_data(path: str) -> pd.DataFrame:
    """
    Load the LendingClub Excel dataset.

    Returns an empty DataFrame with an 'error' flag handled by the caller
    if the file cannot be read, so the app can display a friendly message
    instead of crashing.
    """
    df = pd.read_excel(path, engine="openpyxl")
    return df


@st.cache_data(show_spinner="Preparing data for analysis...")
def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean and engineer features needed for the dashboard.

    Handles missing values, type conversions, and derives analytical
    columns (default flag, FICO average, credit utilization bucket, etc.)
    without assuming any columns beyond those documented for this dataset.
    """
    data = df.copy()

    # --- Standardize column names (strip whitespace) ---------------------
    data.columns = [c.strip() for c in data.columns]

    # --- Term: convert "36 months" -> 36 (int) ---------------------------
    if "term" in data.columns:
        data["term"] = (
            data["term"].astype(str).str.extract(r"(\d+)").astype(float)
        )

    # --- Interest rate / revolving utilization: strip "%" if stored as text
    for col in ["int_rate", "revol_util"]:
        if col in data.columns and data[col].dtype == object:
            data[col] = (
                data[col].astype(str).str.replace("%", "", regex=False)
            )
            data[col] = pd.to_numeric(data[col], errors="coerce")
        elif col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    # --- Numeric coercion for core numeric fields -------------------------
    numeric_cols = [
        "loan_amnt", "funded_amnt", "installment", "annual_inc", "dti",
        "fico_range_low", "fico_range_high", "inq_last_6mths", "open_acc",
        "total_acc", "last_pymnt_amnt", "last_fico_range_low",
        "last_fico_range_high",
    ]
    for col in numeric_cols:
        if col in data.columns:
            data[col] = pd.to_numeric(data[col], errors="coerce")

    # --- Dates -------------------------------------------------------------
    if "issue_d" in data.columns:
        data["issue_d"] = pd.to_datetime(data["issue_d"], errors="coerce")
        data["issue_year"] = data["issue_d"].dt.year

    # --- Categorical cleanup -------------------------------------------
    categorical_cols = [
        "grade", "sub_grade", "emp_length", "home_ownership",
        "verification_status", "loan_status", "purpose", "addr_state",
    ]
    for col in categorical_cols:
        if col in data.columns:
            data[col] = data[col].astype(str).str.strip()
            data[col] = data[col].replace({"nan": np.nan, "None": np.nan})

    # --- Derived: average FICO score ------------------------------------
    if {"fico_range_low", "fico_range_high"}.issubset(data.columns):
        data["fico_avg"] = (data["fico_range_low"] + data["fico_range_high"]) / 2

    if {"last_fico_range_low", "last_fico_range_high"}.issubset(data.columns):
        data["last_fico_avg"] = (
            data["last_fico_range_low"] + data["last_fico_range_high"]
        ) / 2

    # --- Derived: outcome flags -------------------------------------------
    if "loan_status" in data.columns:
        data["is_default"] = data["loan_status"].isin(DEFAULT_STATUSES)
        data["is_fully_paid"] = data["loan_status"].isin(FULLY_PAID_STATUSES)
        data["is_open"] = data["loan_status"].isin(OPEN_STATUSES)
        data["is_resolved"] = data["is_default"] | data["is_fully_paid"]

    # --- Drop rows with no loan_status (cannot be analyzed for risk) ------
    if "loan_status" in data.columns:
        data = data[data["loan_status"].notna()]

    # --- Fill remaining missing values sensibly ----------------------------
    if "emp_length" in data.columns:
        data["emp_length"] = data["emp_length"].fillna("Unknown")
    if "home_ownership" in data.columns:
        data["home_ownership"] = data["home_ownership"].fillna("Unknown")
    if "verification_status" in data.columns:
        data["verification_status"] = data["verification_status"].fillna("Unknown")
    if "annual_inc" in data.columns:
        data["annual_inc"] = data["annual_inc"].fillna(data["annual_inc"].median())
    if "dti" in data.columns:
        data["dti"] = data["dti"].fillna(data["dti"].median())
    if "revol_util" in data.columns:
        data["revol_util"] = data["revol_util"].fillna(data["revol_util"].median())

    return data


# --------------------------------------------------------------------------
# 2. SIDEBAR FILTERS
# --------------------------------------------------------------------------
def build_sidebar_filters(df: pd.DataFrame) -> dict:
    """Render sidebar widgets and return the selected filter values."""
    st.sidebar.image(
        "https://img.icons8.com/color/96/000000/money-bag.png", width=60
    )
    st.sidebar.title("🔎 Dashboard Filters")
    st.sidebar.caption(
        "Use the filters below to narrow the loan population. "
        "All KPIs, charts, and insights update automatically."
    )

    filters = {}

    def multiselect_filter(label, col, help_text=""):
        if col in df.columns:
            options = sorted(df[col].dropna().unique().tolist())
            selected = st.sidebar.multiselect(
                label, options, default=[], help=help_text
            )
            filters[col] = selected if selected else options
        else:
            filters[col] = None

    st.sidebar.subheader("Loan Characteristics")
    multiselect_filter("Loan Grade", "grade", "Filter by LendingClub risk grade (A–G).")
    multiselect_filter("Loan Purpose", "purpose", "Reason the borrower requested funds.")
    multiselect_filter("Loan Status", "loan_status", "Current repayment status of the loan.")
    multiselect_filter("Loan Term (months)", "term", "36 or 60 month repayment term.")

    st.sidebar.subheader("Borrower Characteristics")
    multiselect_filter("State", "addr_state", "Borrower's state of residence.")
    multiselect_filter("Home Ownership", "home_ownership", "Borrower's housing status.")
    multiselect_filter(
        "Verification Status", "verification_status",
        "Whether income was verified by LendingClub.",
    )

    # Numeric range filters (bonus usability, not required but low risk)
    st.sidebar.subheader("Ranges")
    if "int_rate" in df.columns and df["int_rate"].notna().any():
        lo, hi = float(df["int_rate"].min()), float(df["int_rate"].max())
        filters["int_rate_range"] = st.sidebar.slider(
            "Interest Rate (%)", lo, hi, (lo, hi)
        )
    else:
        filters["int_rate_range"] = None

    if "annual_inc" in df.columns and df["annual_inc"].notna().any():
        lo, hi = float(df["annual_inc"].min()), float(df["annual_inc"].quantile(0.99))
        filters["annual_inc_range"] = st.sidebar.slider(
            "Annual Income ($)", 0.0, hi, (0.0, hi)
        )
    else:
        filters["annual_inc_range"] = None

    return filters


def apply_filters(df: pd.DataFrame, filters: dict) -> pd.DataFrame:
    """Apply the sidebar filter selections to the dataframe."""
    filtered = df.copy()

    for col in ["grade", "purpose", "loan_status", "term", "addr_state",
                "home_ownership", "verification_status"]:
        if filters.get(col) is not None and col in filtered.columns:
            filtered = filtered[filtered[col].isin(filters[col])]

    if filters.get("int_rate_range") and "int_rate" in filtered.columns:
        lo, hi = filters["int_rate_range"]
        filtered = filtered[filtered["int_rate"].between(lo, hi)]

    if filters.get("annual_inc_range") and "annual_inc" in filtered.columns:
        lo, hi = filters["annual_inc_range"]
        filtered = filtered[filtered["annual_inc"].between(lo, hi)]

    return filtered


# --------------------------------------------------------------------------
# 3. KPI CARDS
# --------------------------------------------------------------------------
def render_kpis(df: pd.DataFrame) -> None:
    """Display top-line summary metrics."""
    st.subheader("📊 Portfolio Summary")

    total_loans = len(df)
    total_amount = df["loan_amnt"].sum() if "loan_amnt" in df.columns else np.nan
    avg_rate = df["int_rate"].mean() if "int_rate" in df.columns else np.nan
    avg_income = df["annual_inc"].mean() if "annual_inc" in df.columns else np.nan
    avg_loan = df["loan_amnt"].mean() if "loan_amnt" in df.columns else np.nan

    resolved = df[df["is_resolved"]] if "is_resolved" in df.columns else pd.DataFrame()
    default_rate = (
        resolved["is_default"].mean() * 100 if len(resolved) > 0 else np.nan
    )
    paid_rate = (
        resolved["is_fully_paid"].mean() * 100 if len(resolved) > 0 else np.nan
    )

    row1 = st.columns(4)
    row1[0].metric("Total Loans", f"{total_loans:,}")
    row1[1].metric("Total Loan Amount", f"${total_amount:,.0f}" if pd.notna(total_amount) else "N/A")
    row1[2].metric("Average Interest Rate", f"{avg_rate:.2f}%" if pd.notna(avg_rate) else "N/A")
    row1[3].metric("Average Loan Amount", f"${avg_loan:,.0f}" if pd.notna(avg_loan) else "N/A")

    row2 = st.columns(4)
    row2[0].metric("Average Annual Income", f"${avg_income:,.0f}" if pd.notna(avg_income) else "N/A")
    row2[1].metric(
        "Default Rate (resolved loans)",
        f"{default_rate:.2f}%" if pd.notna(default_rate) else "N/A",
        help="Charged Off / Default loans as a % of all fully resolved (paid or defaulted) loans.",
    )
    row2[2].metric(
        "Fully Paid Rate (resolved loans)",
        f"{paid_rate:.2f}%" if pd.notna(paid_rate) else "N/A",
        help="Fully Paid loans as a % of all fully resolved (paid or defaulted) loans.",
    )
    row2[3].metric("Resolved Loans Analyzed", f"{len(resolved):,}")

    st.caption(
        "Default and Fully Paid rates are calculated only on **resolved** loans "
        "(Fully Paid, Charged Off, or Default) to avoid diluting risk metrics "
        "with loans that are still Current or too new to have an outcome."
    )


# --------------------------------------------------------------------------
# 4. VISUALIZATIONS
# --------------------------------------------------------------------------
def chart_loan_status_distribution(df: pd.DataFrame):
    counts = df["loan_status"].value_counts().reset_index()
    counts.columns = ["loan_status", "count"]
    fig = px.bar(
        counts, x="count", y="loan_status", orientation="h",
        title="Loan Status Distribution",
        labels={"count": "Number of Loans", "loan_status": "Loan Status"},
        color="count", color_continuous_scale="Blues",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
    return fig


def chart_grade_default_rate(df: pd.DataFrame):
    resolved = df[df["is_resolved"]]
    grp = resolved.groupby("grade")["is_default"].mean().reset_index()
    grp["is_default"] *= 100
    grp = grp.sort_values("grade")
    fig = px.bar(
        grp, x="grade", y="is_default",
        title="Default Rate by Loan Grade",
        labels={"is_default": "Default Rate (%)", "grade": "Loan Grade"},
        color="is_default", color_continuous_scale="Reds",
        text_auto=".1f",
    )
    return fig


def chart_purpose_loan_count(df: pd.DataFrame):
    counts = df["purpose"].value_counts().reset_index()
    counts.columns = ["purpose", "count"]
    fig = px.bar(
        counts, x="count", y="purpose", orientation="h",
        title="Loan Count by Purpose",
        labels={"count": "Number of Loans", "purpose": "Loan Purpose"},
        color="count", color_continuous_scale="Teal",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"}, showlegend=False)
    return fig


def chart_purpose_default_rate(df: pd.DataFrame):
    resolved = df[df["is_resolved"]]
    grp = resolved.groupby("purpose")["is_default"].mean().reset_index()
    grp["is_default"] *= 100
    grp = grp.sort_values("is_default", ascending=False)
    fig = px.bar(
        grp, x="is_default", y="purpose", orientation="h",
        title="Default Rate by Loan Purpose",
        labels={"is_default": "Default Rate (%)", "purpose": "Loan Purpose"},
        color="is_default", color_continuous_scale="OrRd",
        text_auto=".1f",
    )
    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    return fig


def chart_loan_amount_distribution(df: pd.DataFrame):
    fig = px.histogram(
        df, x="loan_amnt", nbins=50,
        title="Loan Amount Distribution",
        labels={"loan_amnt": "Loan Amount ($)"},
        color_discrete_sequence=[PRIMARY_COLOR],
    )
    return fig


def chart_interest_rate_by_grade(df: pd.DataFrame):
    fig = px.box(
        df, x="grade", y="int_rate", color="grade",
        title="Interest Rate Distribution by Grade",
        labels={"int_rate": "Interest Rate (%)", "grade": "Loan Grade"},
        category_orders={"grade": sorted(df["grade"].dropna().unique())},
    )
    fig.update_layout(showlegend=False)
    return fig


def chart_fico_vs_status(df: pd.DataFrame):
    fig = px.box(
        df, x="loan_status", y="fico_avg", color="loan_status",
        title="FICO Score by Loan Status",
        labels={"fico_avg": "Average FICO Score", "loan_status": "Loan Status"},
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-30)
    return fig


def chart_dti_distribution(df: pd.DataFrame):
    fig = px.histogram(
        df, x="dti", nbins=50,
        title="Debt-to-Income (DTI) Ratio Distribution",
        labels={"dti": "DTI Ratio (%)"},
        color_discrete_sequence=[NEUTRAL_COLOR],
    )
    return fig


def chart_income_distribution(df: pd.DataFrame):
    capped = df[df["annual_inc"] <= df["annual_inc"].quantile(0.99)]
    fig = px.histogram(
        capped, x="annual_inc", nbins=50,
        title="Annual Income Distribution (capped at 99th percentile)",
        labels={"annual_inc": "Annual Income ($)"},
        color_discrete_sequence=[SAFE_COLOR],
    )
    return fig


def chart_home_ownership_status(df: pd.DataFrame):
    grp = df.groupby(["home_ownership", "loan_status"]).size().reset_index(name="count")
    fig = px.bar(
        grp, x="home_ownership", y="count", color="loan_status",
        title="Home Ownership vs Loan Status",
        labels={"count": "Number of Loans", "home_ownership": "Home Ownership"},
        barmode="stack",
    )
    return fig


def chart_geographic_distribution(df: pd.DataFrame):
    grp = df.groupby("addr_state").agg(
        loan_count=("loan_amnt", "count"),
        total_amount=("loan_amnt", "sum"),
    ).reset_index()
    fig = px.choropleth(
        grp, locations="addr_state", locationmode="USA-states",
        color="loan_count", scope="usa",
        title="Loan Volume by State",
        labels={"loan_count": "Number of Loans"},
        color_continuous_scale="Blues",
        hover_data={"total_amount": ":$,.0f"},
    )
    return fig


def chart_correlation_heatmap(df: pd.DataFrame):
    numeric_cols = [
        c for c in [
            "loan_amnt", "int_rate", "installment", "annual_inc", "dti",
            "fico_avg", "inq_last_6mths", "open_acc", "revol_util",
            "total_acc", "last_pymnt_amnt",
        ] if c in df.columns
    ]
    corr = df[numeric_cols].corr()
    fig = px.imshow(
        corr, text_auto=".2f", aspect="auto",
        title="Correlation Heatmap of Numerical Loan Variables",
        color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
    )
    return fig


def render_visualizations(df: pd.DataFrame) -> None:
    """Render all Plotly charts, organized into logical tabs."""
    st.subheader("📈 Interactive Visualizations")

    tab_overview, tab_risk, tab_borrower, tab_geo = st.tabs(
        ["Loan Overview", "Risk & Grade Analysis", "Borrower Profile", "Geography & Correlation"]
    )

    with tab_overview:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(chart_loan_status_distribution(df), use_container_width=True)
        with col2:
            st.plotly_chart(chart_purpose_loan_count(df), use_container_width=True)

        col3, col4 = st.columns(2)
        with col3:
            st.plotly_chart(chart_loan_amount_distribution(df), use_container_width=True)
        with col4:
            st.plotly_chart(chart_interest_rate_by_grade(df), use_container_width=True)

    with tab_risk:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(chart_grade_default_rate(df), use_container_width=True)
        with col2:
            st.plotly_chart(chart_purpose_default_rate(df), use_container_width=True)

        st.plotly_chart(chart_fico_vs_status(df), use_container_width=True)

    with tab_borrower:
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(chart_dti_distribution(df), use_container_width=True)
        with col2:
            st.plotly_chart(chart_income_distribution(df), use_container_width=True)

        st.plotly_chart(chart_home_ownership_status(df), use_container_width=True)

    with tab_geo:
        st.plotly_chart(chart_geographic_distribution(df), use_container_width=True)
        st.plotly_chart(chart_correlation_heatmap(df), use_container_width=True)


# --------------------------------------------------------------------------
# 5. BUSINESS INSIGHTS PANEL
# --------------------------------------------------------------------------
def generate_insights(df: pd.DataFrame) -> dict:
    """
    Compute automated business insights from the filtered dataset.
    Returns a dictionary of insight strings grouped by topic.
    """
    insights = {}
    resolved = df[df["is_resolved"]]

    if len(resolved) == 0:
        return {"warning": "Not enough resolved loans in the current filter selection to generate insights."}

    # --- Grade risk ranking -------------------------------------------
    grade_risk = resolved.groupby("grade")["is_default"].mean().sort_values()
    if len(grade_risk) > 0:
        safest_grade = grade_risk.index[0]
        riskiest_grade = grade_risk.index[-1]
        insights["grade"] = (
            f"Grade **{safest_grade}** loans have the lowest default rate "
            f"({grade_risk.iloc[0]*100:.1f}%), while Grade **{riskiest_grade}** "
            f"loans have the highest ({grade_risk.iloc[-1]*100:.1f}%)."
        )

    # --- Purpose risk ranking -------------------------------------------
    purpose_risk = resolved.groupby("purpose")["is_default"].mean().sort_values()
    if len(purpose_risk) > 0:
        safest_purpose = purpose_risk.index[0]
        riskiest_purpose = purpose_risk.index[-1]
        insights["purpose"] = (
            f"**{safest_purpose.title()}** loans are the safest purpose category "
            f"({purpose_risk.iloc[0]*100:.1f}% default), whereas "
            f"**{riskiest_purpose.title()}** loans carry the highest risk "
            f"({purpose_risk.iloc[-1]*100:.1f}% default)."
        )

    # --- FICO relationship -------------------------------------------
    if "fico_avg" in resolved.columns:
        fico_default = resolved[resolved["is_default"]]["fico_avg"].mean()
        fico_paid = resolved[resolved["is_fully_paid"]]["fico_avg"].mean()
        insights["fico"] = (
            f"Borrowers who fully repaid had an average FICO score of "
            f"**{fico_paid:.0f}**, compared to **{fico_default:.0f}** for borrowers "
            f"who defaulted — a gap of **{fico_paid - fico_default:.0f} points**."
        )

    # --- DTI relationship -------------------------------------------
    if "dti" in resolved.columns:
        dti_default = resolved[resolved["is_default"]]["dti"].mean()
        dti_paid = resolved[resolved["is_fully_paid"]]["dti"].mean()
        insights["dti"] = (
            f"Defaulted loans carried an average DTI of **{dti_default:.1f}%**, "
            f"versus **{dti_paid:.1f}%** for fully paid loans, suggesting higher "
            "debt burdens are associated with elevated default risk."
        )

    # --- Income relationship -------------------------------------------
    if "annual_inc" in resolved.columns:
        inc_default = resolved[resolved["is_default"]]["annual_inc"].mean()
        inc_paid = resolved[resolved["is_fully_paid"]]["annual_inc"].mean()
        insights["income"] = (
            f"Fully paid borrowers report a higher average annual income "
            f"(**${inc_paid:,.0f}**) than defaulted borrowers (**${inc_default:,.0f}**)."
        )

    # --- Home ownership -------------------------------------------
    if "home_ownership" in resolved.columns:
        home_risk = resolved.groupby("home_ownership")["is_default"].mean().sort_values()
        if len(home_risk) > 0:
            insights["home"] = (
                f"Borrowers with home ownership status **{home_risk.index[0]}** show the "
                f"lowest default rate ({home_risk.iloc[0]*100:.1f}%), while status "
                f"**{home_risk.index[-1]}** shows the highest ({home_risk.iloc[-1]*100:.1f}%)."
            )

    # --- Interest rate vs risk -------------------------------------------
    if "int_rate" in resolved.columns:
        rate_default = resolved[resolved["is_default"]]["int_rate"].mean()
        rate_paid = resolved[resolved["is_fully_paid"]]["int_rate"].mean()
        insights["rate"] = (
            f"Defaulted loans were priced at a higher average interest rate "
            f"(**{rate_default:.2f}%**) than fully paid loans (**{rate_paid:.2f}%**), "
            "consistent with risk-based pricing."
        )

    # --- Best / worst borrower profile (grade + purpose combo) -----------
    combo = resolved.groupby(["grade", "purpose"]).filter(lambda g: len(g) >= 30)
    if len(combo) > 0:
        combo_risk = combo.groupby(["grade", "purpose"])["is_default"].agg(["mean", "count"])
        combo_risk = combo_risk[combo_risk["count"] >= 30].sort_values("mean")
        if len(combo_risk) > 0:
            best = combo_risk.index[0]
            worst = combo_risk.index[-1]
            insights["profile"] = (
                f"The lowest-risk borrower profile is **Grade {best[0]} / {best[1].title()}** "
                f"loans ({combo_risk.iloc[0]['mean']*100:.1f}% default), while the "
                f"highest-risk profile is **Grade {worst[0]} / {worst[1].title()}** loans "
                f"({combo_risk.iloc[-1]['mean']*100:.1f}% default), based on segments "
                "with at least 30 loans."
            )

    return insights


def render_insights_panel(df: pd.DataFrame) -> None:
    """Display the automated business insights panel."""
    st.subheader("💡 Business Insights & Underwriting Recommendations")
    st.caption(
        "These insights are generated automatically from the current filter "
        "selection and update in real time."
    )

    insights = generate_insights(df)

    if "warning" in insights:
        st.warning(insights["warning"])
        return

    col1, col2 = st.columns(2)
    with col1:
        if "grade" in insights:
            st.success(f"**Loan Grade Risk:** {insights['grade']}")
        if "purpose" in insights:
            st.info(f"**Loan Purpose Risk:** {insights['purpose']}")
        if "fico" in insights:
            st.info(f"**FICO Score Impact:** {insights['fico']}")
        if "home" in insights:
            st.info(f"**Home Ownership:** {insights['home']}")

    with col2:
        if "dti" in insights:
            st.warning(f"**Debt-to-Income Impact:** {insights['dti']}")
        if "income" in insights:
            st.info(f"**Income Impact:** {insights['income']}")
        if "rate" in insights:
            st.warning(f"**Interest Rate & Risk:** {insights['rate']}")

    if "profile" in insights:
        st.markdown("---")
        st.markdown(f"### 🎯 Highest & Lowest Risk Borrower Profiles\n{insights['profile']}")

    with st.expander("📋 Underwriting Recommendations (auto-generated)"):
        st.markdown(
            """
- **Tighten pricing or documentation requirements** for grades and purposes
  flagged above as higher-risk, particularly where FICO and DTI trends
  reinforce the pattern.
- **Prioritize income verification** for applications with high requested
  loan amounts relative to stated income, since verified borrowers tend to
  show more stable repayment behavior.
- **Monitor DTI thresholds** closely — segments with elevated DTI show
  meaningfully higher default rates and may warrant stricter caps.
- **Use FICO score bands as an early screening signal**, in combination with
  loan purpose, to refine risk-based pricing tiers.
- **Re-evaluate the riskiest grade/purpose combinations** identified above
  for potential rate adjustments or tightened underwriting criteria.
            """
        )


# --------------------------------------------------------------------------
# MAIN APPLICATION
# --------------------------------------------------------------------------
def main():
    st.title("💰 LendingClub Loan Performance Dashboard")
    st.markdown(
        "An interactive analytics dashboard supporting **underwriting decisions**, "
        "**pricing strategy**, and **portfolio risk management** for LendingClub's "
        "Risk & Analytics team."
    )

    # --- Load data with error handling ---------------------------------
    try:
        raw_df = load_data(DATA_PATH)
    except FileNotFoundError:
        st.error(
            f"Could not find the dataset file `{DATA_PATH}`. "
            "Please ensure the Excel file is placed in the app's root directory "
            "(same folder as `app.py`) before running the dashboard."
        )
        st.stop()
    except Exception as e:
        st.error(f"An error occurred while loading the dataset: {e}")
        st.stop()

    try:
        df = preprocess_data(raw_df)
    except Exception as e:
        st.error(f"An error occurred while preprocessing the dataset: {e}")
        st.stop()

    if df.empty:
        st.warning("The dataset loaded successfully but contains no usable rows after preprocessing.")
        st.stop()

    # --- Sidebar filters -------------------------------------------------
    filters = build_sidebar_filters(df)
    filtered_df = apply_filters(df, filters)

    st.sidebar.markdown("---")
    st.sidebar.caption(f"Showing **{len(filtered_df):,}** of **{len(df):,}** total loans.")

    if filtered_df.empty:
        st.warning("No loans match the current filter selection. Please broaden your filters.")
        st.stop()

    # --- KPI Cards -------------------------------------------------------
    render_kpis(filtered_df)
    st.markdown("---")

    # --- Visualizations ----------------------------------------------------
    render_visualizations(filtered_df)
    st.markdown("---")

    # --- Business Insights -------------------------------------------------
    render_insights_panel(filtered_df)
    st.markdown("---")

    # --- Raw data explorer (nice-to-have, wrapped in expander) -----------
    with st.expander("🔍 View Filtered Raw Data"):
        st.dataframe(filtered_df, use_container_width=True)
        st.caption(f"{len(filtered_df):,} rows × {len(filtered_df.columns)} columns")

    st.markdown("---")
    st.caption(
        "Built for LendingClub Risk & Analytics leadership | "
        "Data source: LendingClub loan-level historical data (2007–2018 Q4)"
    )


if __name__ == "__main__":
    main()
