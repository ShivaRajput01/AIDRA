import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
)


# ============================================================
# AIDRA - PROPER MODEL VALIDATION
# ============================================================

print("=" * 60)
print("AIDRA MODEL VALIDATION - UNSEEN TEST DATA")
print("=" * 60)


# 1. Load dataset
df = pd.read_csv("data/raw/creditcard.csv")

X = df.drop("Class", axis=1)
y = df["Class"]


# 2. Create the SAME train/test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)


# 3. Load saved model and scaler
model = joblib.load("models/xgboost_fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")


# 4. Scale ONLY Time and Amount
X_train = X_train.copy()
X_test = X_test.copy()

X_train[["Time", "Amount"]] = scaler.transform(
    X_train[["Time", "Amount"]]
)

X_test[["Time", "Amount"]] = scaler.transform(
    X_test[["Time", "Amount"]]
)


# 5. Generate predictions ONLY on unseen test data
fraud_probability = model.predict_proba(X_test)[:, 1]

threshold = 0.70

predictions = (fraud_probability >= threshold).astype(int)


# ============================================================
# 6. VALIDATION RESULTS
# ============================================================

print("\nTEST DATA")
print("-" * 60)

print("Total test transactions :", len(y_test))
print("Actual fraud cases      :", y_test.sum())
print("Actual legitimate cases :", (y_test == 0).sum())


print("\nCONFUSION MATRIX")
print("-" * 60)

cm = confusion_matrix(y_test, predictions)

print(cm)


print("\nCLASSIFICATION REPORT")
print("-" * 60)

print(
    classification_report(
        y_test,
        predictions,
        digits=4,
        target_names=["Legitimate", "Fraud"]
    )
)


print("ROC-AUC :", round(roc_auc_score(y_test, fraud_probability), 4))

print(
    "PR-AUC  :",
    round(average_precision_score(y_test, fraud_probability), 4)
)

print("\nDecision Threshold :", threshold)


# ============================================================
# 7. CONFUSION MATRIX DETAILS
# ============================================================

tn, fp, fn, tp = cm.ravel()

print("\nCONFUSION MATRIX DETAILS")
print("-" * 60)

print("True Negatives  :", tn)
print("False Positives  :", fp)
print("False Negatives  :", fn)
print("True Positives   :", tp)


# ============================================================
# 8. BUSINESS INTERPRETATION
# ============================================================

print("\nAIDRA INTERPRETATION")
print("-" * 60)

print(f"Fraud Detection Recall    : {tp / (tp + fn):.4f}")
print(f"Fraud Detection Precision : {tp / (tp + fp):.4f}")

print("\nAIDRA validation completed successfully.")
print("=" * 60)