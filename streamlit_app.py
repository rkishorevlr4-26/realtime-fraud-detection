import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st
import xgboost as xgb

st.set_page_config(
    page_title="Real-Time Fraud Detection Command Center",
    page_icon="🛡️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


@st.cache_resource
def load_assets():
    xgb_model = xgb.XGBClassifier()
    xgb_model.load_model(MODELS_DIR / "xgb_fraud_model.json")

    artifacts = joblib.load(MODELS_DIR / "fraud_scoring_artifacts.joblib")
    explainer = shap.TreeExplainer(xgb_model)

    # Load compact sample of test transactions (all frauds + 500 legit)
    test_df = pd.read_parquet(PROCESSED_DIR / "test_fraud.parquet")
    frauds = test_df[test_df["Class"] == 1]
    legits = test_df[test_df["Class"] == 0].head(500)
    sample_df = pd.concat([frauds, legits]).sort_values("tx_id").reset_index(drop=True)
    return xgb_model, artifacts, explainer, sample_df


xgb_model, artifacts, explainer, sample_df = load_assets()
iso_forest = artifacts["iso_forest"]
iso_min = artifacts["iso_min"]
iso_max = artifacts["iso_max"]
DEFAULT_THRESH = float(artifacts["optimal_threshold"])
FEATURE_COLS = artifacts["feature_cols"]

# --- Sidebar Controls ---
st.sidebar.header("🛡️ Transaction Simulator")
filter_type = st.sidebar.radio(
    "Filter Out-of-Time Test Stream",
    ["All Sampled (575)", "Actual Frauds Only (75)", "Legitimate Only (500)"],
)

if "Frauds" in filter_type:
    view_df = sample_df[sample_df["Class"] == 1].reset_index(drop=True)
elif "Legitimate" in filter_type:
    view_df = sample_df[sample_df["Class"] == 0].reset_index(drop=True)
else:
    view_df = sample_df

selected_tx = st.sidebar.selectbox(
    "Select Transaction ID",
    view_df["tx_id"].astype(int).tolist(),
)

threshold = st.sidebar.slider(
    "Block Decision Threshold",
    min_value=0.05,
    max_value=0.95,
    value=round(DEFAULT_THRESH, 2),
    step=0.01,
    help="Optimized via business cost sweep (€10 review cost vs. full fraud loss).",
)

# --- Score Selected Transaction ---
tx_row = view_df[view_df["tx_id"] == selected_tx].iloc[0]
X_single = pd.DataFrame([[tx_row[c] for c in FEATURE_COLS]], columns=FEATURE_COLS)

t0 = time.perf_counter()
fraud_prob = float(xgb_model.predict_proba(X_single)[0, 1])
raw_iso = float(-iso_forest.decision_function(X_single)[0])
anomaly_score = float(np.clip((raw_iso - iso_min) / (iso_max - iso_min + 1e-8), 0.0, 1.0))
shap_vals = explainer.shap_values(X_single)[0]
latency_ms = (time.perf_counter() - t0) * 1000

if fraud_prob >= threshold:
    decision = "BLOCK"
    badge = "🔴 BLOCK TRANSACTION"
elif fraud_prob >= threshold * 0.5 or anomaly_score >= 0.85:
    decision = "STEP_UP_OTP"
    badge = "🟡 STEP-UP 2FA / OTP"
else:
    decision = "APPROVE"
    badge = "🟢 APPROVE"

actual_label = "FRAUD (Class 1)" if int(tx_row["Class"]) == 1 else "LEGITIMATE (Class 0)"

# --- Main Dashboard ---
st.title("🛡️ Real-Time Credit Card Fraud Detection System")
st.markdown(
    f"**Transaction:** `TXN_{int(selected_tx)}` | **Account Cohort:** `{tx_row['account_id']}` | **Ground Truth:** `{actual_label}`"
)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Fraud Probability", f"{fraud_prob * 100:.2f}%", f"Threshold: {threshold * 100:.0f}%")
c2.metric("Isolation Forest Anomaly", f"{anomaly_score:.3f}", "0 = Normal, 1 = Outlier")
c3.metric("Gateway Decision", badge)
c4.metric("Inference Latency", f"{latency_ms:.1f} ms", "SLA < 50 ms")

st.divider()

col_left, col_right = st.columns([1.2, 1])

with col_left:
    st.subheader("🔍 SHAP Local Risk Attribution (Top 10 Drivers)")
    top_idx = np.argsort(np.abs(shap_vals))[::-1][:10][::-1]
    top_feats = [FEATURE_COLS[i] for i in top_idx]
    top_contributions = [float(shap_vals[i]) for i in top_idx]
    colors = ["#d9534f" if v > 0 else "#2b5c8f" for v in top_contributions]

    fig = go.Figure(
        go.Bar(
            x=top_contributions,
            y=top_feats,
            orientation="h",
            marker_color=colors,
        )
    )
    fig.update_layout(
        xaxis_title="SHAP Impact on Fraud Log-Odds (+ Increases Risk, - Decreases Risk)",
        height=400,
        margin=dict(l=10, r=10, t=20, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)

with col_right:
    st.subheader("📊 SQL Behavioral & Telemetry Snapshot")
    telemetry = pd.DataFrame(
        {
            "Signal": [
                "Scaled Transaction Amount",
                "Log Amount",
                "Seconds Since Last Tx (Scaled)",
                "1-Hour Account Velocity (Scaled)",
                "24-Hour Account Velocity (Scaled)",
                "Spend Ratio vs Prev-20 Avg",
                "Hour of Day (0-23)",
                "Late-Night Flag (12 AM - 5 AM)",
            ],
            "Value": [
                round(float(tx_row["Amount"]), 3),
                round(float(tx_row["log_amount"]), 3),
                round(float(tx_row["sec_since_last_tx"]), 3),
                round(float(tx_row["tx_count_1h"]), 3),
                round(float(tx_row["tx_count_24h"]), 3),
                round(float(tx_row["amount_to_avg_ratio"]), 3),
                int(tx_row["hour_of_day"]),
                int(tx_row["is_night_tx"]),
            ],
        }
    )
    st.dataframe(telemetry, use_container_width=True, hide_index=True)
