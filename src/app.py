import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AIDRA | Fraud Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# PATHS
# --------------------------------------------------

MODEL_PATH = "models/xgboost_fraud_model.pkl"
SCALER_PATH = "models/scaler.pkl"
DATA_PATH = "data/raw/creditcard.csv"

THRESHOLD = 0.70

# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return model, scaler


model, scaler = load_model()

# --------------------------------------------------
# LOAD DEMO DATA
# --------------------------------------------------

@st.cache_data
def load_demo_data():
    try:
        df = pd.read_csv(DATA_PATH)
        return df
    except Exception:
        return None


demo_df = load_demo_data()

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown(
    """
    <style>

    .main-title {
        font-size: 42px;
        font-weight: 700;
        margin-bottom: 0px;
    }

    .subtitle {
        font-size: 18px;
        color: #777;
        margin-bottom: 25px;
    }

    .risk-high {
        padding: 18px;
        border-radius: 12px;
        background-color: #ffe5e5;
        border-left: 6px solid #ff4b4b;
        font-size: 22px;
        font-weight: 700;
    }

    .risk-low {
        padding: 18px;
        border-radius: 12px;
        background-color: #e6f7ed;
        border-left: 6px solid #21c477;
        font-size: 22px;
        font-weight: 700;
    }

    .section-title {
        font-size: 25px;
        font-weight: 650;
        margin-top: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    '<div class="main-title">🛡️ AIDRA Fraud Detection System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Driven Intelligent Risk Analysis for Credit Card Transactions'
    '</div>',
    unsafe_allow_html=True
)

st.markdown(
    """
    AIDRA uses an **XGBoost machine learning model** to analyze
    transaction patterns and estimate the probability of fraud.
    """
)

st.divider()

# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("🛡️ AIDRA")

    st.markdown(
        """
        **AI-Driven Intelligent Risk Analysis**

        Machine-learning based credit-card fraud detection system.
        """
    )

    st.divider()

    st.subheader("Model")

    st.write("Algorithm: **XGBoost**")
    st.write("Features: **30**")
    st.write("Decision Threshold: **0.70**")

    st.divider()

    st.subheader("Validation")

    st.write("ROC-AUC: **0.9807**")
    st.write("PR-AUC: **0.8751**")
    st.write("Fraud Precision: **0.8901**")
    st.write("Fraud Recall: **0.8265**")

    st.divider()

    st.caption(
        "AIDRA — AI-Driven Intelligent Risk Analysis"
    )

# --------------------------------------------------
# MODEL PERFORMANCE
# --------------------------------------------------

st.markdown(
    '<div class="section-title">📈 Model Performance</div>',
    unsafe_allow_html=True
)

metric1, metric2, metric3, metric4 = st.columns(4)

with metric1:
    st.metric("ROC-AUC", "0.9807")

with metric2:
    st.metric("PR-AUC", "0.8751")

with metric3:
    st.metric("Fraud Precision", "89.01%")

with metric4:
    st.metric("Fraud Recall", "82.65%")

st.divider()

# --------------------------------------------------
# DEMO TRANSACTIONS
# --------------------------------------------------

st.markdown(
    '<div class="section-title">⚡ Quick Demo</div>',
    unsafe_allow_html=True
)

st.write(
    "Use a real transaction from the dataset to demonstrate "
    "how AIDRA classifies legitimate and fraudulent transactions."
)

demo_col1, demo_col2, demo_col3 = st.columns(3)

demo_transaction = None

if demo_df is not None:

    with demo_col1:

        if st.button(
            "🟢 Load Legitimate Demo",
            width="stretch"
        ):

            legitimate_rows = demo_df[
                demo_df["Class"] == 0
            ]

            demo_transaction = legitimate_rows.iloc[0].to_dict()

            st.session_state["demo_transaction"] = demo_transaction

    with demo_col2:

        if st.button(
            "🔴 Load Fraud Demo",
            width="stretch"
        ):

            fraud_rows = demo_df[
                demo_df["Class"] == 1
            ]

            demo_transaction = fraud_rows.iloc[0].to_dict()

            st.session_state["demo_transaction"] = demo_transaction

    with demo_col3:

        if st.button(
            "🔄 Clear Transaction",
            width="stretch"
        ):

            if "demo_transaction" in st.session_state:
                del st.session_state["demo_transaction"]

# --------------------------------------------------
# GET DEMO VALUES
# --------------------------------------------------

demo_transaction = st.session_state.get(
    "demo_transaction",
    None
)

# --------------------------------------------------
# TRANSACTION INPUT
# --------------------------------------------------

st.markdown(
    '<div class="section-title">🔍 Transaction Analysis</div>',
    unsafe_allow_html=True
)

st.write(
    "Enter transaction information below. "
    "Time and Amount are standardized using the same scaler "
    "used during model training."
)

# --------------------------------------------------
# TIME + AMOUNT
# --------------------------------------------------

col1, col2 = st.columns(2)

with col1:

    default_time = (
        float(demo_transaction["Time"])
        if demo_transaction is not None
        else 0.0
    )

    time_value = st.number_input(
        "Transaction Time",
        value=default_time
    )

with col2:

    default_amount = (
        float(demo_transaction["Amount"])
        if demo_transaction is not None
        else 100.0
    )

    amount_value = st.number_input(
        "Transaction Amount",
        min_value=0.0,
        value=default_amount
    )

# --------------------------------------------------
# V1-V28
# --------------------------------------------------

st.info(
    "The V1–V28 variables are PCA-transformed transaction features."
)

features = {}

cols = st.columns(4)

for i in range(1, 29):

    feature_name = f"V{i}"

    if demo_transaction is not None:
        default_value = float(
            demo_transaction[feature_name]
        )
    else:
        default_value = 0.0

    with cols[(i - 1) % 4]:

        features[feature_name] = st.number_input(
            feature_name,
            value=default_value,
            format="%.6f"
        )

# --------------------------------------------------
# ANALYZE BUTTON
# --------------------------------------------------

st.divider()

analyze = st.button(
    "🚀 Analyze Transaction",
    width="stretch"
)

# --------------------------------------------------
# PREDICTION
# --------------------------------------------------

if analyze:

    data = {
        "Time": time_value
    }

    data.update(features)

    data["Amount"] = amount_value

    input_df = pd.DataFrame([data])

    # Ensure correct column order
    input_df = input_df[
        [
            "Time",
            "V1", "V2", "V3", "V4", "V5",
            "V6", "V7", "V8", "V9", "V10",
            "V11", "V12", "V13", "V14", "V15",
            "V16", "V17", "V18", "V19", "V20",
            "V21", "V22", "V23", "V24", "V25",
            "V26", "V27", "V28",
            "Amount"
        ]
    ]

    # --------------------------------------------------
    # SCALE
    # --------------------------------------------------

    input_df[["Time", "Amount"]] = scaler.transform(
        input_df[["Time", "Amount"]]
    )

    # --------------------------------------------------
    # PREDICTION
    # --------------------------------------------------

    fraud_probability = float(
        model.predict_proba(input_df)[0][1]
    )

    prediction_binary = (
        fraud_probability >= THRESHOLD
    )

    if prediction_binary:

        prediction = "🚨 FRAUDULENT TRANSACTION"
        risk = "HIGH RISK"

    else:

        prediction = "✅ LEGITIMATE TRANSACTION"
        risk = "LOW RISK"

    # --------------------------------------------------
    # RESULTS
    # --------------------------------------------------

    st.divider()

    st.markdown(
        '<div class="section-title">📊 AIDRA Prediction</div>',
        unsafe_allow_html=True
    )

    result1, result2, result3 = st.columns(3)

    with result1:

        st.metric(
            "Fraud Probability",
            f"{fraud_probability * 100:.2f}%"
        )

    with result2:

        st.metric(
            "Decision Threshold",
            f"{THRESHOLD:.2f}"
        )

    with result3:

        st.metric(
            "Risk Level",
            risk
        )

    # --------------------------------------------------
    # RESULT MESSAGE
    # --------------------------------------------------

    if prediction_binary:

        st.markdown(
            f"""
            <div class="risk-high">
                🚨 {prediction}<br>
                <span style="font-size:16px;">
                AIDRA recommends reviewing this transaction.
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            f"""
            <div class="risk-low">
                ✅ {prediction}<br>
                <span style="font-size:16px;">
                No significant fraud risk detected.
                </span>
            </div>
            """,
            unsafe_allow_html=True
        )

    # --------------------------------------------------
    # PROBABILITY
    # --------------------------------------------------

    st.subheader("Fraud Probability")

    st.progress(
        min(max(fraud_probability, 0.0), 1.0)
    )

    st.caption(
        f"Estimated fraud probability: "
        f"{fraud_probability * 100:.2f}%"
    )

    # --------------------------------------------------
    # TRANSACTION SUMMARY
    # --------------------------------------------------

    st.subheader("📋 Transaction Summary")

    summary = pd.DataFrame(
        {
            "Parameter": [
                "Transaction Time",
                "Transaction Amount",
                "Fraud Probability",
                "Decision Threshold",
                "Prediction",
                "Risk Level"
            ],
            "Value": [
                f"{time_value:.2f}",
                f"{amount_value:.2f}",
                f"{fraud_probability * 100:.2f}%",
                f"{THRESHOLD:.2f}",
                prediction,
                risk
            ]
        }
    )

    st.dataframe(
        summary,
        width="stretch",
        hide_index=True
    )

    # --------------------------------------------------
    # DEMO VERIFICATION
    # --------------------------------------------------

    if demo_transaction is not None:

        actual_class = demo_transaction["Class"]

        actual_label = (
            "FRAUD"
            if actual_class == 1
            else "LEGITIMATE"
        )

        st.subheader("🧪 Demo Verification")

        verification_col1, verification_col2 = st.columns(2)

        with verification_col1:

            st.metric(
                "Actual Dataset Label",
                actual_label
            )

        with verification_col2:

            predicted_label = (
                "FRAUD"
                if prediction_binary
                else "LEGITIMATE"
            )

            if predicted_label == actual_label:

                st.success(
                    "✅ AIDRA prediction matches the dataset label."
                )

            else:

                st.warning(
                    "⚠️ AIDRA prediction differs from the dataset label."
                )

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AIDRA — AI-Driven Intelligent Risk Analysis | "
    "XGBoost Fraud Detection | "
    "ROC-AUC 0.9807 | PR-AUC 0.8751"
)

