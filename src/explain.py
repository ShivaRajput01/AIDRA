# AIDRA — SHAP Explainability Module

import pandas as pd
import joblib
import shap

MODEL_PATH = "models/xgboost_fraud_model.pkl"
SCALER_PATH = "models/scaler.pkl"
DATA_PATH = "data/raw/creditcard.csv"


# Load trained model and scaler
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


def prepare_transaction(transaction):
    """Prepare transaction using the same preprocessing as training."""

    transaction = transaction.copy()

    transaction[["Time", "Amount"]] = scaler.transform(
        transaction[["Time", "Amount"]]
    )

    return transaction


def explain_transaction(transaction):
    """Return SHAP feature contributions for one transaction."""

    transaction = prepare_transaction(transaction)

    explainer = shap.TreeExplainer(model)

    shap_values = explainer.shap_values(transaction)

    # Handle SHAP output formats safely
    if isinstance(shap_values, list):
        values = shap_values[1][0]
    else:
        values = shap_values[0]

    explanation = pd.DataFrame({
        "Feature": transaction.columns,
        "SHAP Value": values
    })

    explanation["Absolute SHAP"] = explanation["SHAP Value"].abs()

    explanation = explanation.sort_values(
        "Absolute SHAP",
        ascending=False
    ).reset_index(drop=True)

    return explanation


def get_prediction(transaction, threshold=0.70):
    """Return fraud probability and prediction."""

    prepared = prepare_transaction(transaction)

    probability = model.predict_proba(prepared)[0][1]

    prediction = (
        "FRAUD"
        if probability >= threshold
        else "LEGITIMATE"
    )

    return probability, prediction


if __name__ == "__main__":

    # Load dataset
    df = pd.read_csv(DATA_PATH)

    # First transaction for testing
    transaction = df.drop("Class", axis=1).iloc[[0]].copy()

    probability, prediction = get_prediction(transaction)

    explanation = explain_transaction(transaction)

    print("=" * 60)
    print("AIDRA SHAP EXPLANATION")
    print("=" * 60)

    print(f"Fraud Probability : {probability:.4f}")
    print(f"Prediction        : {prediction}")

    print("\nTop contributing features:")

    for _, row in explanation.head(10).iterrows():

        direction = (
            "↑ Fraud risk"
            if row["SHAP Value"] > 0
            else "↓ Fraud risk"
        )

        print(
            f"{row['Feature']:10s} "
            f"{row['SHAP Value']: .6f} "
            f"({direction})"
        )

    print("=" * 60)