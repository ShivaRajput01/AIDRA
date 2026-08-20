import pandas as pd
import joblib

# Load saved model and scaler
model = joblib.load("models/xgboost_fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")

# Load one transaction from dataset
df = pd.read_csv("data/raw/creditcard.csv")

# Take first transaction
transaction = df.drop("Class", axis=1).iloc[[0]].copy()

# Scale Time and Amount exactly like training
transaction[["Time", "Amount"]] = scaler.transform(
    transaction[["Time", "Amount"]]
)

# Prediction probability
probability = model.predict_proba(transaction)[0][1]

# Fraud threshold selected from our analysis
threshold = 0.70

if probability >= threshold:
    result = "FRAUD"
else:
    result = "LEGITIMATE"

print("=" * 50)
print("AIDRA FRAUD DETECTION")
print("=" * 50)
print(f"Fraud Probability : {probability:.4f}")
print(f"Threshold         : {threshold}")
print(f"Prediction        : {result}")
print("=" * 50)