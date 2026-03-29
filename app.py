"""
ClaimGuard Dashboard
Interactive fraud detection dashboard for auto insurance claims.
"""
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from src.flag_engine import load_and_flag

# ---- Page Config ----
st.set_page_config(
    page_title="ClaimGuard",
    page_icon="\U0001F6E1",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Custom CSS ----
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    div[data-testid="stMetric"] {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 8px;
        padding: 12px 16px;
    }
    div[data-testid="stMetric"] label { font-size: 0.85rem; color: #6c757d; }
    div[data-testid="stMetric"] div[data-testid="stMetricValue"] { font-size: 1.6rem; }
    .flag-high { color: #dc3545; font-weight: 600; }
    .flag-med { color: #fd7e14; font-weight: 600; }
    .flag-low { color: #ffc107; font-weight: 600; }
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_data():
    csv_path = Path(__file__).parent / "data" / "insurance_claims.csv"
    return load_and_flag(str(csv_path))


claims, flags, scores = load_data()

# ---- Sidebar Filters ----
st.sidebar.title("\U0001F6E1 ClaimGuard")
st.sidebar.markdown("Insurance Claims Fraud Detection")
st.sidebar.markdown("---")

# Filter by flag category
all_categories = ["All"] + sorted(flags["category"].unique().tolist()) if not flags.empty else ["All"]
selected_category = st.sidebar.selectbox("Flag Category", all_categories)

# Filter by incident type
all_incident_types = ["All"] + sorted(claims["incident_type"].unique().tolist())
selected_incident = st.sidebar.selectbox("Incident Type", all_incident_types)

# Filter by risk level
risk_filter = st.sidebar.select_slider(
    "Minimum Risk Score",
    options=list(range(0, int(claims["risk_score"].max()) + 2)),
    value=0,
)

# Show only flagged
only_flagged = st.sidebar.checkbox("Show only flagged claims", value=False)

# Show known fraud
show_fraud_col = st.sidebar.checkbox("Show fraud label (validation)", value=False)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**How it works:** 12 rule-based detection flags "
    "across 4 categories. Every flag includes a "
    "human-readable explanation."
)

# ---- Apply Filters ----
filtered_claims = claims.copy()
if selected_incident != "All":
    filtered_claims = filtered_claims[filtered_claims["incident_type"] == selected_incident]
if risk_filter > 0:
    filtered_claims = filtered_claims[filtered_claims["risk_score"] >= risk_filter]
if only_flagged:
    filtered_claims = filtered_claims[filtered_claims["flag_count"] > 0]

filtered_flags = flags.copy()
if selected_category != "All" and not flags.empty:
    filtered_flags = filtered_flags[filtered_flags["category"] == selected_category]
if selected_incident != "All" and not flags.empty:
    relevant_policies = filtered_claims["policy_number"].tolist()
    filtered_flags = filtered_flags[filtered_flags["policy_number"].isin(relevant_policies)]

# ==== MAIN CONTENT ====
st.title("\U0001F6E1 ClaimGuard")
st.markdown("Rule-based fraud detection for auto insurance claims. "
            "Every flag is explainable. No black-box models.")

# ---- KPI Row ----
col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Total Claims", f"{len(filtered_claims):,}")
flagged_count = int(filtered_claims[filtered_claims["flag_count"] > 0].shape[0])
col2.metric("Flagged Claims", f"{flagged_count:,}")
col3.metric("Flag Rate", f"{flagged_count / max(len(filtered_claims), 1) * 100:.1f}%")
col4.metric("Total Flags", f"{len(filtered_flags):,}")
avg_score = filtered_claims.loc[filtered_claims["risk_score"] > 0, "risk_score"].mean()
col5.metric("Avg Risk Score", f"{avg_score:.1f}" if pd.notna(avg_score) else "0")

st.markdown("---")

# ---- Charts Row ----
chart_col1, chart_col2 = st.columns(2)

with chart_col1:
    st.subheader("Flags by Category")
    if not filtered_flags.empty:
        cat_counts = filtered_flags["category"].value_counts().reset_index()
        cat_counts.columns = ["Category", "Count"]
        fig_cat = px.bar(
            cat_counts, x="Category", y="Count",
            color="Category",
            color_discrete_map={
                "Claim Amount": "#dc3545",
                "Temporal": "#fd7e14",
                "Behavioral": "#0d6efd",
                "Statistical": "#6f42c1",
            },
        )
        fig_cat.update_layout(
            showlegend=False, height=340,
            margin=dict(t=20, b=40, l=40, r=20),
            xaxis_title="", yaxis_title="Flag Count",
        )
        st.plotly_chart(fig_cat, use_container_width=True)
    else:
        st.info("No flags match current filters.")

with chart_col2:
    st.subheader("Flag Distribution by Type")
    if not filtered_flags.empty:
        code_counts = filtered_flags["flag_code"].value_counts().head(10).reset_index()
        code_counts.columns = ["Flag", "Count"]
        fig_codes = px.bar(
            code_counts, x="Count", y="Flag", orientation="h",
            color="Count",
            color_continuous_scale="OrRd",
        )
        fig_codes.update_layout(
            showlegend=False, height=340,
            margin=dict(t=20, b=40, l=20, r=20),
            yaxis=dict(autorange="reversed"),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_codes, use_container_width=True)

st.markdown("---")

# ---- Second Charts Row ----
chart_col3, chart_col4 = st.columns(2)

with chart_col3:
    st.subheader("Claim Amount Distribution")
    fig_dist = go.Figure()
    unflagged = filtered_claims[filtered_claims["flag_count"] == 0]["total_claim_amount"]
    flagged_amounts = filtered_claims[filtered_claims["flag_count"] > 0]["total_claim_amount"]

    if len(unflagged) > 0:
        fig_dist.add_trace(go.Histogram(
            x=unflagged, name="Unflagged", marker_color="#adb5bd",
            opacity=0.7, nbinsx=30,
        ))
    if len(flagged_amounts) > 0:
        fig_dist.add_trace(go.Histogram(
            x=flagged_amounts, name="Flagged", marker_color="#dc3545",
            opacity=0.7, nbinsx=30,
        ))
    fig_dist.update_layout(
        barmode="overlay", height=340,
        margin=dict(t=20, b=40, l=40, r=20),
        xaxis_title="Total Claim Amount ($)", yaxis_title="Count",
        legend=dict(yanchor="top", y=0.95, xanchor="right", x=0.95),
    )
    st.plotly_chart(fig_dist, use_container_width=True)

with chart_col4:
    st.subheader("Risk Score vs Claim Amount")
    scatter_data = filtered_claims[filtered_claims["risk_score"] > 0].copy()
    if len(scatter_data) > 0:
        fig_scatter = px.scatter(
            scatter_data,
            x="total_claim_amount", y="risk_score",
            color="flag_count",
            color_continuous_scale="YlOrRd",
            hover_data=["policy_number", "incident_type"],
            size="flag_count", size_max=12,
        )
        fig_scatter.update_layout(
            height=340,
            margin=dict(t=20, b=40, l=40, r=20),
            xaxis_title="Total Claim Amount ($)", yaxis_title="Risk Score",
        )
        st.plotly_chart(fig_scatter, use_container_width=True)
    else:
        st.info("No flagged claims to display.")

st.markdown("---")

# ---- Claims Table ----
st.subheader("Claims Detail")

display_cols = [
    "policy_number", "incident_type", "incident_severity",
    "total_claim_amount", "months_as_customer",
    "risk_score", "flag_count",
]
if show_fraud_col:
    display_cols.append("fraud_reported")

sorted_claims = filtered_claims.sort_values("risk_score", ascending=False)

st.dataframe(
    sorted_claims[display_cols].reset_index(drop=True),
    use_container_width=True,
    height=400,
    column_config={
        "policy_number": st.column_config.TextColumn("Policy #", width="small"),
        "incident_type": st.column_config.TextColumn("Incident Type", width="medium"),
        "incident_severity": st.column_config.TextColumn("Severity", width="small"),
        "total_claim_amount": st.column_config.NumberColumn(
            "Claim Amount", format="$%d", width="small"
        ),
        "months_as_customer": st.column_config.NumberColumn("Tenure (mo)", width="small"),
        "risk_score": st.column_config.ProgressColumn(
            "Risk Score", min_value=0,
            max_value=max(float(filtered_claims["risk_score"].max()), 1),
            format="%.0f",
        ),
        "flag_count": st.column_config.NumberColumn("Flags", width="small"),
        "fraud_reported": st.column_config.TextColumn("Fraud?", width="small"),
    },
)

st.markdown("---")

# ---- Claim Drill-Down ----
st.subheader("Claim Drill-Down")
st.markdown("Select a policy number to see all flags and detailed analysis.")

flagged_policies = sorted_claims[sorted_claims["flag_count"] > 0]["policy_number"].tolist()
if flagged_policies:
    selected_policy = st.selectbox(
        "Select Policy", flagged_policies,
        format_func=lambda x: f"{x} (Score: {claims[claims['policy_number']==x]['risk_score'].values[0]:.0f})"
    )

    claim_row = claims[claims["policy_number"] == selected_policy].iloc[0]
    claim_flags = flags[flags["policy_number"] == selected_policy]

    detail_col1, detail_col2 = st.columns(2)

    with detail_col1:
        st.markdown("**Claim Details**")
        details = {
            "Incident Type": claim_row["incident_type"],
            "Incident Severity": claim_row["incident_severity"],
            "Total Claim": f"${claim_row['total_claim_amount']:,.0f}",
            "Injury Claim": f"${claim_row['injury_claim']:,.0f}",
            "Property Claim": f"${claim_row['property_claim']:,.0f}",
            "Vehicle Claim": f"${claim_row['vehicle_claim']:,.0f}",
            "Annual Premium": f"${claim_row['policy_annual_premium']:,.2f}",
            "Customer Tenure": f"{claim_row['months_as_customer']} months",
            "Incident Hour": f"{int(claim_row['incident_hour_of_day'])}:00",
            "Witnesses": int(claim_row["witnesses"]),
            "Police Report": claim_row["police_report_available"],
            "Vehicle": f"{int(claim_row['auto_year'])} {claim_row['auto_make']} {claim_row['auto_model']}",
        }
        for k, v in details.items():
            st.markdown(f"**{k}:** {v}")

    with detail_col2:
        st.markdown("**Triggered Flags**")
        if not claim_flags.empty:
            for _, flag_row in claim_flags.iterrows():
                severity = int(flag_row["severity"])
                if severity >= 4:
                    icon = "\U0001F534"
                elif severity >= 3:
                    icon = "\U0001F7E0"
                else:
                    icon = "\U0001F7E1"
                st.markdown(
                    f"{icon} **{flag_row['flag_code']}** "
                    f"(Severity: {severity}/5, {flag_row['category']})"
                )
                st.markdown(f"  {flag_row['explanation']}")
                st.markdown("")
        else:
            st.success("No flags triggered for this claim.")

    # Distribution comparison
    st.markdown("**Where this claim falls**")
    comp_col1, comp_col2 = st.columns(2)

    with comp_col1:
        same_type = claims[claims["incident_type"] == claim_row["incident_type"]]
        fig_comp = go.Figure()
        fig_comp.add_trace(go.Histogram(
            x=same_type["total_claim_amount"],
            name=f"All {claim_row['incident_type']}",
            marker_color="#adb5bd", opacity=0.7, nbinsx=25,
        ))
        fig_comp.add_vline(
            x=claim_row["total_claim_amount"],
            line_dash="dash", line_color="#dc3545", line_width=2,
            annotation_text=f"This claim: ${claim_row['total_claim_amount']:,.0f}",
            annotation_position="top right",
        )
        fig_comp.update_layout(
            title=f"Claim Amount vs {claim_row['incident_type']} Distribution",
            height=300, margin=dict(t=40, b=40, l=40, r=20),
            showlegend=False,
            xaxis_title="Claim Amount ($)",
        )
        st.plotly_chart(fig_comp, use_container_width=True)

    with comp_col2:
        ratio = claim_row["total_claim_amount"] / max(claim_row["policy_annual_premium"], 1)
        all_ratios = claims["total_claim_amount"] / claims["policy_annual_premium"].clip(lower=1)
        fig_ratio = go.Figure()
        fig_ratio.add_trace(go.Histogram(
            x=all_ratios, name="All Claims",
            marker_color="#adb5bd", opacity=0.7, nbinsx=30,
        ))
        fig_ratio.add_vline(
            x=ratio, line_dash="dash", line_color="#dc3545", line_width=2,
            annotation_text=f"This claim: {ratio:.1f}x",
            annotation_position="top right",
        )
        fig_ratio.update_layout(
            title="Claim-to-Premium Ratio Distribution",
            height=300, margin=dict(t=40, b=40, l=40, r=20),
            showlegend=False,
            xaxis_title="Claim / Premium Ratio",
        )
        st.plotly_chart(fig_ratio, use_container_width=True)

else:
    st.info("No flagged claims found with current filters.")

# ---- Validation Section ----
st.markdown("---")
st.subheader("Validation Against Known Fraud Labels")
st.markdown(
    "The dataset includes a `fraud_reported` label. This section shows "
    "how well the rule-based flags align with known fraud."
)

val_col1, val_col2, val_col3 = st.columns(3)

actual_fraud = claims[claims["fraud_reported"] == "Y"]
flagged_claims = claims[claims["flag_count"] > 0]
caught = actual_fraud[actual_fraud["flag_count"] > 0]

val_col1.metric("Known Fraud Claims", len(actual_fraud))
val_col2.metric("Fraud Caught by Flags", f"{len(caught)} / {len(actual_fraud)}")
val_col3.metric("Catch Rate", f"{len(caught) / max(len(actual_fraud), 1) * 100:.1f}%")

# Fraud vs flags heatmap
st.markdown("**Average Flag Count by Fraud Status**")
fraud_comparison = claims.groupby("fraud_reported").agg(
    avg_risk_score=("risk_score", "mean"),
    avg_flags=("flag_count", "mean"),
    avg_claim=("total_claim_amount", "mean"),
    count=("policy_number", "count"),
).round(2)
fraud_comparison.index.name = "Fraud Reported"
st.dataframe(fraud_comparison, use_container_width=True)
