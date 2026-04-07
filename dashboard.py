
import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
import pickle

st.set_page_config(page_title="Fraud Detection Dashboard",
                   page_icon="🔍", layout="wide")
st.title("UPI Fraud Detection — Real-Time Monitor")

# ── Constants ─────────────────────────────────────────────────────────────────
N_USERS        = 500
N_TRANSACTIONS = 50000
FRAUD_RATE     = 0.015

FEATURES = [
    "amount", "log_amount", "amount_zscore", "is_large_txn",
    "hour", "hour_sin", "hour_cos", "is_late_night", "is_weekend",
    "geo_mismatch", "is_foreign", "new_device", "new_account",
    "high_risk_user", "daily_txn_count", "rolling_3_avg", "amt_vs_rolling",
    "composite_risk", "account_age_days",
]

# ── Data generation functions (copied from notebook) ──────────────────────────
def generate_upi_data(n_users=N_USERS, n_txn=N_TRANSACTIONS,
                      fraud_rate=FRAUD_RATE):
    np.random.seed(42)

    users = pd.DataFrame({
        "user_id":           range(n_users),
        "avg_txn_amt":       np.random.lognormal(mean=7.5, sigma=1.2, size=n_users),
        "std_txn_amt":       np.random.lognormal(mean=6.0, sigma=0.8, size=n_users),
        "home_state":        np.random.choice(
            ["MH", "DL", "KA", "TN", "WB", "GJ", "RJ", "UP"], size=n_users
        ),
        "account_age_days":  np.random.randint(30, 2000, size=n_users),
        "is_high_risk_user": np.random.binomial(1, 0.05, size=n_users),
    })

    txn_user_ids = np.random.randint(0, n_users, size=n_txn)
    timestamps   = pd.date_range("2023-01-01", periods=n_txn, freq="10min")
    timestamps   = timestamps + pd.to_timedelta(
        np.random.randint(0, 600, n_txn), unit="s"
    )

    df = pd.DataFrame({
        "txn_id":      range(n_txn),
        "user_id":     txn_user_ids,
        "timestamp":   np.random.choice(timestamps, size=n_txn, replace=False),
        "merchant_id": np.random.randint(1, 5000, n_txn),
        "txn_state":   np.random.choice(
            ["MH", "DL", "KA", "TN", "WB", "GJ", "RJ", "UP", "FOREIGN"],
            size=n_txn,
            p=[0.20, 0.18, 0.12, 0.10, 0.08, 0.07, 0.07, 0.08, 0.10]
        ),
        "device_id":   np.random.randint(1, n_users * 2, n_txn),
        "channel":     np.random.choice(
            ["UPI", "NETBANKING", "DEBIT_CARD", "CREDIT_CARD"],
            size=n_txn, p=[0.55, 0.15, 0.20, 0.10]
        ),
    })

    df = df.merge(users, on="user_id")
    df = df.sort_values("timestamp").reset_index(drop=True)

    df["amount"] = np.abs(
        np.random.normal(df["avg_txn_amt"], df["std_txn_amt"])
    ).clip(10)

    n_fraud   = int(n_txn * fraud_rate)
    fraud_idx = np.random.choice(df.index, size=n_fraud, replace=False)
    df["is_fraud"] = 0
    df.loc[fraud_idx, "is_fraud"] = 1

    # Pattern 1: High amount (account takeover)
    high_amt_fraud = fraud_idx[:n_fraud // 3]
    df.loc[high_amt_fraud, "amount"] = np.random.lognormal(
        mean=10.5, sigma=0.8, size=len(high_amt_fraud)
    )

    # Pattern 2: Foreign / unusual state
    state_fraud = fraud_idx[n_fraud // 3: 2 * n_fraud // 3]
    df.loc[state_fraud, "txn_state"] = "FOREIGN"

    # Pattern 3: Late night
    late_fraud = fraud_idx[2 * n_fraud // 3:]
    df.loc[late_fraud, "timestamp"] = df.loc[late_fraud, "timestamp"].apply(
        lambda t: t.replace(hour=np.random.randint(2, 4))
    )

    return df, users


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df = df.sort_values(["user_id", "timestamp"]).reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df["hour"]        = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)
    df["hour_sin"]    = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"]    = np.cos(2 * np.pi * df["hour"] / 24)
    df["is_late_night"] = df["hour"].between(2, 4).astype(int)

    df["amount_zscore"] = (
        (df["amount"] - df["avg_txn_amt"]) /
        df["std_txn_amt"].replace(0, 1)
    )
    df["log_amount"]  = np.log1p(df["amount"])
    df["is_large_txn"] = (df["amount"] > df["avg_txn_amt"] * 5).astype(int)

    df = df.sort_values(["user_id", "timestamp"])
    df["date"] = df["timestamp"].dt.date
    daily_counts = (
        df.groupby(["user_id", "date"])
        .size()
        .reset_index(name="daily_txn_count")
    )
    df = df.merge(daily_counts, on=["user_id", "date"], how="left")

    df["rolling_3_avg"] = (
        df.groupby("user_id")["amount"]
        .transform(lambda x: x.rolling(3, min_periods=1).mean())
    )
    df["amt_vs_rolling"] = df["amount"] / df["rolling_3_avg"].replace(0, 1)

    df["geo_mismatch"] = (df["txn_state"] != df["home_state"]).astype(int)
    df["is_foreign"]   = (df["txn_state"] == "FOREIGN").astype(int)

    df["new_device"]    = (df["device_id"] > N_USERS).astype(int)
    df["new_account"]   = (df["account_age_days"] < 90).astype(int)
    df["high_risk_user"] = df["is_high_risk_user"]

    df["composite_risk"] = (
        df["is_large_txn"] * 0.3 +
        df["geo_mismatch"] * 0.2 +
        df["is_late_night"] * 0.2 +
        df["new_device"] * 0.15 +
        df["high_risk_user"] * 0.15
    )

    return df


# ── Load model ────────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    with open("fraud_model.pkl", "rb") as f:
        return pickle.load(f)


@st.cache_data
def load_data():
    df_raw, _ = generate_upi_data()
    df        = engineer_features(df_raw)
    # Use FEATURES from the pkl if available, else fall back to module-level
    return df


try:
    artifacts = load_model()
    # Prefer feature list saved in the model artifact
    FEATURES_USE = artifacts.get("features", FEATURES)

    df = load_data()

    X    = df[FEATURES_USE].fillna(df[FEATURES_USE].median())
    X_sc = artifacts["scaler"].transform(X)

    iso_scores = -artifacts["iso"].score_samples(X_sc)
    iso_norm   = artifacts["iso_norm"].transform(iso_scores.reshape(-1, 1)).ravel()
    xgb_proba  = artifacts["xgb"].predict_proba(X_sc)[:, 1]

    df["fraud_score"] = artifacts["w_if"] * iso_norm + artifacts["w_xgb"] * xgb_proba
    df["flagged"]     = (df["fraud_score"] >= artifacts["threshold"]).astype(int)

except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

# ── Sidebar filters ───────────────────────────────────────────────────────────
with st.sidebar:
    st.header("Filters")
    min_score = st.slider("Min Fraud Score", 0.0, 1.0, 0.5, 0.05)
    channel_f = st.multiselect("Channel", df["channel"].unique(),
                                default=df["channel"].unique())
    state_f   = st.multiselect("State", df["txn_state"].unique(),
                                default=df["txn_state"].unique())

filtered = df[
    (df["fraud_score"] >= min_score) &
    (df["channel"].isin(channel_f)) &
    (df["txn_state"].isin(state_f))
]

# ── Top metrics ───────────────────────────────────────────────────────────────
st.subheader("Live Metrics")
m1, m2, m3, m4, m5 = st.columns(5)
m1.metric("Total Transactions", f"{len(df):,}")
m2.metric("Flagged",            f"{df['flagged'].sum():,}")
m3.metric("Actual Fraud",       f"{df['is_fraud'].sum():,}")
m4.metric("Alert Rate",         f"{df['flagged'].mean()*100:.2f}%")
m5.metric("Fraud Caught",
          f"{(df[df['is_fraud']==1]['flagged'].mean()*100):.1f}%",
          help="Recall — % of actual fraud flagged")

st.divider()

# ── Fraud score distribution ──────────────────────────────────────────────────
st.subheader("Fraud Score Distribution")
col1, col2 = st.columns(2)

with col1:
    fig_dist = go.Figure()
    fig_dist.add_trace(go.Histogram(
        x=df[df["is_fraud"]==0]["fraud_score"],
        name="Legitimate", opacity=0.7,
        marker_color="#3b82f6", nbinsx=50
    ))
    fig_dist.add_trace(go.Histogram(
        x=df[df["is_fraud"]==1]["fraud_score"],
        name="Fraud", opacity=0.7,
        marker_color="#ef4444", nbinsx=50
    ))
    fig_dist.add_vline(
        x=artifacts["threshold"],
        line_dash="dash", line_color="white",
        annotation_text=f"Threshold={artifacts['threshold']:.2f}"
    )
    fig_dist.update_layout(
        template="plotly_dark", height=350,
        title="Score Distribution by True Label",
        barmode="overlay",
        xaxis_title="Fraud Score", yaxis_title="Count"
    )
    st.plotly_chart(fig_dist, use_container_width=True)

with col2:
    hourly = df.groupby("hour").agg(
        total=("txn_id", "count"),
        fraud=("is_fraud", "sum")
    ).reset_index()
    hourly["fraud_rate"] = hourly["fraud"] / hourly["total"] * 100

    fig_hour = go.Figure()
    fig_hour.add_bar(
        x=hourly["hour"], y=hourly["fraud_rate"],
        marker_color="#f59e0b",
        text=[f"{v:.1f}%" for v in hourly["fraud_rate"]],
        textposition="outside"
    )
    fig_hour.update_layout(
        template="plotly_dark", height=350,
        title="Fraud Rate by Hour of Day",
        xaxis_title="Hour", yaxis_title="Fraud Rate (%)"
    )
    st.plotly_chart(fig_hour, use_container_width=True)

st.divider()

# ── Fraud by state & channel ──────────────────────────────────────────────────
st.subheader("Fraud by State & Channel")
col3, col4 = st.columns(2)

with col3:
    state_fraud = df.groupby("txn_state").agg(
        fraud_rate=("is_fraud", "mean"),
        total=("txn_id", "count")
    ).reset_index().sort_values("fraud_rate", ascending=False)

    fig_state = px.bar(
        state_fraud, x="txn_state", y="fraud_rate",
        color="fraud_rate", color_continuous_scale="Reds",
        template="plotly_dark", height=320,
        labels={"txn_state": "State", "fraud_rate": "Fraud Rate"},
        title="Fraud Rate by State"
    )
    st.plotly_chart(fig_state, use_container_width=True)

with col4:
    channel_fraud = df.groupby("channel").agg(
        fraud_rate=("is_fraud", "mean"),
        flagged_rate=("flagged", "mean")
    ).reset_index()

    fig_ch = go.Figure()
    fig_ch.add_bar(
        x=channel_fraud["channel"],
        y=channel_fraud["fraud_rate"] * 100,
        name="Actual Fraud %",
        marker_color="#ef4444"
    )
    fig_ch.add_bar(
        x=channel_fraud["channel"],
        y=channel_fraud["flagged_rate"] * 100,
        name="Flagged %",
        marker_color="#f59e0b"
    )
    fig_ch.update_layout(
        template="plotly_dark", height=320,
        title="Fraud vs Flagged by Channel",
        barmode="group", yaxis_title="%"
    )
    st.plotly_chart(fig_ch, use_container_width=True)

st.divider()

# ── Alert queue ───────────────────────────────────────────────────────────────
st.subheader("Alert Queue — Top Flagged Transactions")

display_cols = [
    "txn_id", "user_id", "amount", "channel",
    "txn_state", "hour", "fraud_score",
    "is_large_txn", "is_late_night",
    "geo_mismatch", "composite_risk", "is_fraud"
]
alert_q = (
    filtered[filtered["flagged"] == 1][display_cols]
    .sort_values("fraud_score", ascending=False)
    .head(50)
    .rename(columns={"is_fraud": "actual_fraud"})
)

def highlight_fraud(row):
    if row["actual_fraud"] == 1:
        return ["background-color: #450a0a"] * len(row)
    return [""] * len(row)

st.dataframe(
    alert_q.style.apply(highlight_fraud, axis=1)
                 .format({"fraud_score": "{:.3f}", "amount": "₹{:,.0f}"}),
    hide_index=True,
    use_container_width=True
)
st.caption("Red rows = confirmed fraud. Sort by fraud_score to prioritise review queue.")

# ── Export ────────────────────────────────────────────────────────────────────
st.divider()
csv = alert_q.to_csv(index=False)
st.download_button("Download Alert Queue CSV", csv,
                   "fraud_alerts.csv", "text/csv")
