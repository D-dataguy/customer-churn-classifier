import streamlit as st
import numpy as np
import joblib
import json
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📊", layout="wide")

@st.cache_resource
def load_model():
    model = joblib.load("model.pkl")
    scaler = joblib.load("scaler.pkl")
    with open("model_stats.json") as f:
        stats = json.load(f)
    return model, scaler, stats

model, scaler, stats = load_model()

st.title("📊 Customer Churn Predictor")
st.markdown("Predict whether a telecom customer will churn using **XGBoost** classification.")

col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("Customer Profile")

    tenure = st.slider("Tenure (months)", 1, 72, 12)
    monthly_charges = st.slider("Monthly Charges ($)", 20.0, 120.0, 65.0, step=0.5)
    total_charges = st.number_input("Total Charges ($)", value=float(tenure * monthly_charges), min_value=0.0)

    contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
    contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}

    internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
    internet_map = {"DSL": 0, "Fiber optic": 1, "No": 2}

    tech_support = st.checkbox("Has Tech Support", value=False)
    online_security = st.checkbox("Has Online Security", value=False)
    senior_citizen = st.checkbox("Senior Citizen", value=False)
    dependents = st.checkbox("Has Dependents", value=False)
    paperless_billing = st.checkbox("Paperless Billing", value=True)
    num_services = st.slider("Number of Services Subscribed", 1, 8, 3)

with col2:
    st.subheader("Churn Risk Assessment")

    features = np.array([[
        tenure, monthly_charges, total_charges,
        contract_map[contract], internet_map[internet_service],
        int(tech_support), int(online_security), int(senior_citizen),
        int(dependents), int(paperless_billing), num_services
    ]])
    features_scaled = scaler.transform(features)
    churn_prob = model.predict_proba(features_scaled)[0][1]
    churn_pred = model.predict(features_scaled)[0]

    risk_color = "#e24b4a" if churn_prob > 0.6 else "#ef9f27" if churn_prob > 0.35 else "#639922"
    risk_label = "High Risk" if churn_prob > 0.6 else "Medium Risk" if churn_prob > 0.35 else "Low Risk"

    st.metric("Churn Probability", f"{churn_prob:.1%}", delta=None)
    st.markdown(f"**Risk Level:** <span style='color:{risk_color}; font-weight:600'>{risk_label}</span>", unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(6, 1.2))
    ax.barh([0], [1], color="#f0f0f0", height=0.5)
    ax.barh([0], [churn_prob], color=risk_color, height=0.5)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    ax.set_title("Churn Probability Gauge", fontsize=10)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)

    st.divider()
    st.subheader("Model Performance")
    m1, m2, m3 = st.columns(3)
    m1.metric("AUC-ROC", f"{stats['metrics']['auc']:.3f}")
    m2.metric("Accuracy", f"{stats['metrics']['accuracy']:.1%}")
    m3.metric("F1 (Churn)", f"{stats['metrics']['f1_churn']:.3f}")

    st.divider()
    st.subheader("Confusion Matrix")
    cm = np.array(stats["confusion_matrix"])
    fig2, ax2 = plt.subplots(figsize=(4, 3))
    im = ax2.imshow(cm, cmap="Blues")
    ax2.set_xticks([0, 1]); ax2.set_yticks([0, 1])
    ax2.set_xticklabels(["No Churn", "Churn"])
    ax2.set_yticklabels(["No Churn", "Churn"])
    ax2.set_xlabel("Predicted"); ax2.set_ylabel("Actual")
    ax2.set_title("Confusion Matrix")
    for i in range(2):
        for j in range(2):
            ax2.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=12)
    fig2.tight_layout()
    st.pyplot(fig2)

st.divider()
st.caption("Built with XGBoost & Streamlit · Customer Churn Classification")
