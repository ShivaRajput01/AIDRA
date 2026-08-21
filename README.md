# AIDRA — AI-Driven Intelligent Risk Analysis for Credit Card Fraud Detection

AIDRA is an AI-driven credit card fraud detection system that analyzes transaction data and predicts whether a transaction is **FRAUD** or **LEGITIMATE**.

## 🚀 Features

* Credit card transaction fraud prediction
* XGBoost-based machine learning model
* Feature scaling using a trained scaler
* Streamlit-based interactive dashboard
* User-friendly transaction prediction interface
* Dataset-label verification
* Input validation before prediction
* Clear prediction results for demonstration

## 🧠 Machine Learning

The project uses **XGBoost** for binary classification.

### Prediction Classes

* `0` → LEGITIMATE
* `1` → FRAUD

The trained model and scaler are stored in the `models/` directory.

## 🛠️ Tech Stack

* **Python**
* **XGBoost**
* **Scikit-learn**
* **Pandas**
* **NumPy**
* **Streamlit**
* **Joblib**
* **Matplotlib / Plotly**

## 📁 Project Structure

```text
AIDRA/
│
├── models/
│   ├── scaler.pkl
│   └── xgboost_fraud_model.pkl
│
├── src/
│   ├── app.py
│   ├── predict.py
│   └── validator.py
│
├── data/
│   ├── raw/          # Local dataset files (not committed)
│   └── processed/
│
├── requirements.txt
└── .gitignore
```

## ⚙️ Setup

Clone the repository:

```bash
git clone https://github.com/ShivaRajput01/AIDRA.git
cd AIDRA
```

Create and activate a virtual environment:

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## ▶️ Run the Application

From the project root:

```bash
streamlit run src/app.py
```

The application will open in the browser.

## 🔐 Data Privacy

The original credit-card dataset is **not included in this repository**. Raw CSV and ZIP dataset files are excluded through `.gitignore`.

## 🔮 Future Improvements

* Real-time transaction monitoring
* Explainable AI using SHAP
* Model performance monitoring
* Fraud-risk scoring
* API deployment
* Cloud-based inference
* Model retraining pipeline
* Advanced fraud analytics dashboard

## 👩‍💻 Author

**Shiva Rajput**

M.Sc. Data Science
Defence Institute of Advanced Technology (DIAT), Pune

---

⭐ If you find this project useful, consider giving the repository a star.
