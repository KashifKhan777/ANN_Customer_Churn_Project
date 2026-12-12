from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.keras"
PREPROCESSOR_PATH = BASE_DIR / "preprocessor.pkl"

st.set_page_config(
    page_title="Bank Customer Churn Predictor",
    page_icon="🏦",
    layout="wide"
)

@st.cache_resource
def load_artifacts():
    """Load the trained ANN and fitted preprocessing transformer once."""
    if not MODEL_PATH.exists() or not PREPROCESSOR_PATH.exists():
        raise FileNotFoundError(
            "Model files are missing. Run all cells in train.ipynb through Step 8 "
            "to create model.keras and preprocessor.pkl."
        )
    return tf.keras.models.load_model(MODEL_PATH), joblib.load(PREPROCESSOR_PATH)

st.title("🏦 Bank Customer Churn Predictor")
st.write(
    "Enter a customer's details to estimate the probability that they will leave "
    "the bank. This is an educational machine-learning demo, not a credit or "
    "customer-treatment decision system."
)

try:
    model, preprocessor = load_artifacts()
except Exception as exc:
    st.error(str(exc))
    st.stop()

st.subheader("Customer information")
with st.form("customer_form"):
    c1, c2, c3 = st.columns(3)

    with c1:
        credit_score = st.number_input("Credit score", min_value=300, max_value=900, value=650, step=1)
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input("Age", min_value=18, max_value=100, value=38, step=1)

    with c2:
        tenure = st.slider("Tenure (years)", min_value=0, max_value=10, value=5)
        balance = st.number_input("Account balance", min_value=0.0, max_value=300000.0, value=75000.0, step=1000.0)
        num_products = st.selectbox("Number of products", [1, 2, 3, 4], index=1)
        has_card = st.selectbox("Has credit card?", ["Yes", "No"])

    with c3:
        active_member = st.selectbox("Is active member?", ["Yes", "No"])
        estimated_salary = st.number_input(
            "Estimated salary", min_value=0.0, max_value=250000.0,
            value=100000.0, step=1000.0
        )
        threshold = st.slider(
            "Decision threshold", min_value=0.30, max_value=0.70,
            value=0.50, step=0.01,
            help="The assignment uses 0.50. Lower thresholds flag more customers as at risk."
        )

    submitted = st.form_submit_button("Predict churn risk", type="primary")

if submitted:
    customer = pd.DataFrame([{
        "CreditScore": int(credit_score),
        "Geography": geography,
        "Gender": gender,
        "Age": int(age),
        "Tenure": int(tenure),
        "Balance": float(balance),
        "NumOfProducts": int(num_products),
        "HasCrCard": 1 if has_card == "Yes" else 0,
        "IsActiveMember": 1 if active_member == "Yes" else 0,
        "EstimatedSalary": float(estimated_salary),
    }])

    expected_columns = [
        "CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
        "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"
    ]
    customer = customer[expected_columns]

    transformed = preprocessor.transform(customer)
    transformed = np.asarray(transformed, dtype=np.float32)
    probability = float(model.predict(transformed, verbose=0).ravel()[0])
    prediction = "likely to LEAVE" if probability >= threshold else "likely to STAY"

    st.divider()
    st.subheader("Prediction")
    m1, m2 = st.columns(2)
    m1.metric("Estimated churn probability", f"{probability:.1%}")
    m2.metric("Decision threshold", f"{threshold:.0%}")

    if probability >= threshold:
        st.error(f"Result: {prediction}")
    else:
        st.success(f"Result: {prediction}")

    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(
        "Interpretation: the probability is the ANN's estimated score, not a guarantee. "
        "Validate the model on representative data before any real business use."
    )

with st.expander("What happens behind the scenes?"):
    st.markdown(
        "1. The app collects the customer's ten input features.  \n"
        "2. It creates a one-row DataFrame with the exact training column names.  \n"
        "3. The saved preprocessor applies StandardScaler and One-Hot Encoding.  \n"
        "4. The ANN returns a probability between 0 and 1.  \n"
        "5. The app compares that probability with the selected threshold."
    )
