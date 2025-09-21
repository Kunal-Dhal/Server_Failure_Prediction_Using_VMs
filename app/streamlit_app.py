import os
import streamlit as st
import pandas as pd
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from models.train_lstm import LSTMModel
from models.utils import scaler, prepare_sequences
from utils.send_email import send_alert

# --- Base directory (project root) ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- Paths ---
MODEL_PATH = os.path.join(BASE_DIR, "models", "saved_model.pth")
DATA_PATH = os.path.join(BASE_DIR, "data", "synthetic_server_dataset.csv")

# --- Ensure dataset & model exist ---
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"❌ Dataset not found at {DATA_PATH}.")
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"❌ Model not found at {MODEL_PATH}.")


@st.cache_resource
def load_model():
    checkpoint = torch.load(MODEL_PATH, map_location=torch.device("cpu"))
    model = LSTMModel(input_dim=5)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint["scaler"]


# --- Helper: Predict failure probability for a server ---
def predict_failure(df_server, horizon):
    model, scaler = load_model()
    features = ["cpu", "ram", "network_latency", "temperature", "error_logs"]
    horizon_map = {"1h": 60, "12h": 720, "24h": 1440}
    steps_ahead = horizon_map[horizon]

    X, _ = prepare_sequences(df_server, features, seq_len=60)
    if len(X) > steps_ahead:
        X_input = torch.tensor(X[-steps_ahead:], dtype=torch.float32)
        with torch.no_grad():
            preds = model(X_input)
            preds = torch.sigmoid(preds).numpy().flatten()  # ensure outputs are 0–1
        prob = preds.mean() * 100
    else:
        # Use average of last 60 labels instead of single value
        prob = df_server["failure_label"].tail(60).mean() * 100
    return prob


# --- Streamlit Layout ---
st.set_page_config(layout="wide")
st.title("⚠️ Server Failure Prediction Dashboard")

# Load full dataset
df = pd.read_csv(DATA_PATH)

# Tabs: Global vs Per-Server
tab1, tab2 = st.tabs(["🌍 Global Overview", "🖥️ Per-Server Detail"])

# --- Global Overview ---
with tab1:
    st.subheader("📊 Global Summary Table")

    # Horizon selection
    horizon_global = st.radio("Prediction Horizon", ["1h", "12h", "24h"], horizontal=True)

    summary = []
    for server in df["server_id"].unique():
        df_server = df[df["server_id"] == server].tail(2000)
        prob = predict_failure(df_server, horizon=horizon_global)

        status = "Healthy"
        if prob > 70:
            status = "Critical"
        elif prob > 40:
            status = "Warning"

        summary.append({
            "Server": server,
            "CPU": df_server["cpu"].iloc[-1],
            "RAM": df_server["ram"].iloc[-1],
            "Latency": df_server["network_latency"].iloc[-1],
            "Temp": df_server["temperature"].iloc[-1],
            "Failure Probability (%)": prob,
            "Status": status
        })

        # Trigger email alert
        if status == "Critical":
            send_alert(f"🚨 Critical Alert: {server} has {prob:.2f}% failure risk in next {horizon_global}.")

    summary_df = pd.DataFrame(summary)
    st.dataframe(summary_df, use_container_width=True)

    # Failure Probability Graph
    st.subheader(f"📉 Failure Probability per Server ({horizon_global})")
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(summary_df["Server"], summary_df["Failure Probability (%)"], color="skyblue")
    ax.axhline(70, color="red", linestyle="--", label="Critical Threshold")
    ax.axhline(40, color="orange", linestyle="--", label="Warning Threshold")
    ax.set_ylabel("Failure Probability (%)")
    ax.set_title(f"Server Failure Risk Levels - {horizon_global}")
    ax.legend()
    st.pyplot(fig)

    # Alerts Panel
    st.subheader("🔔 Active Alerts")
    for row in summary:
        if row["Status"] in ["Warning", "Critical"]:
            color = "red" if row["Status"] == "Critical" else "orange"
            st.markdown(
                f"**<span style='color:{color}'>⚠️ {row['Server']}: {row['Status']} "
                f"({row['Failure Probability (%)']:.2f}% @ {horizon_global})</span>**",
                unsafe_allow_html=True
            )


# --- Per-Server Detail ---
with tab2:
    server = st.selectbox("Select Server", sorted(df["server_id"].unique()))
    horizon = st.radio("Prediction Horizon", ["1h", "12h", "24h"])

    df_server = df[df["server_id"] == server].tail(2000)

    # Ensure timestamp is datetime
    df_server["timestamp"] = pd.to_datetime(df_server["timestamp"])

    st.subheader(f"📊 Recent Data for {server}")
    st.dataframe(df_server.tail(20))

    # Metrics Chart
    st.subheader("📈 Metrics Overview")
    fig, ax = plt.subplots(figsize=(12, 6))
    for col in ["cpu", "ram", "network_latency", "temperature"]:
        ax.plot(df_server["timestamp"], df_server[col], label=col)
    ax.plot(df_server["timestamp"], df_server["failure_label"] * 100, "r--", label="Failure")
    ax.legend()
    ax.set_xlabel("Time")
    ax.set_ylabel("Metric Value")
    fig.autofmt_xdate(rotation=45)
    st.pyplot(fig)

    # Prediction
    st.subheader("🔮 Failure Prediction")
    prob = predict_failure(df_server, horizon)
    status = "Healthy"
    if prob > 70:
        status = "Critical"
    elif prob > 40:
        status = "Warning"

    st.metric("Predicted Failure Probability", f"{prob:.2f}%")
    st.markdown(f"**Status: {status}**")

    if status == "Critical":
        st.error(f"🚨 CRITICAL ALERT: {server} has {prob:.2f}% predicted failure risk!")
        send_alert(f"Critical alert: {server} at {prob:.2f}% risk in next {horizon}")
