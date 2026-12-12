from pathlib import Path

import joblib
import keras
import numpy as np
import pandas as pd
import streamlit as st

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
    """Load the saved ANN and fitted preprocessor once per app session."""
    missing = [p.name for p in (MODEL_PATH, PREPROCESSOR_PATH) if not p.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing deployment file(s): " + ", ".join(missing)
            + ". Upload both files to the GitHub repository root."
        )
    model = keras.models.load_model(MODEL_PATH, compile=False)
    preprocessor = joblib.load(PREPROCESSOR_PATH)
    return model, preprocessor

st.title("🏦 Bank Customer Churn Predictor")
st.write(
    "Enter a customer's details to estimate the probability that they may leave "
    "the bank. This is an educational prediction demo, not a guarantee or a "
    "standalone basis for customer decisions."
)

try:
    model, preprocessor = load_artifacts()
except Exception as exc:
    st.error("The model could not be loaded.")
    st.exception(exc)
    st.stop()

st.subheader("Customer information")
with st.form("customer_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        credit_score = st.number_input("Credit score", 300, 900, 650, 1)
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        age = st.number_input("Age", 18, 100, 38, 1)

    with col2:
        tenure = st.slider("Tenure (years)", 0, 10, 5)
        balance = st.number_input("Account balance", 0.0, 300000.0, 75000.0, 1000.0)
        num_products = st.selectbox("Number of products", [1, 2, 3, 4], index=1)
        has_card = st.selectbox("Has credit card?", ["Yes", "No"])

    with col3:
        active_member = st.selectbox("Is active member?", ["Yes", "No"])
        estimated_salary = st.number_input(
            "Estimated salary", 0.0, 250000.0, 100000.0, 1000.0
        )
        threshold = st.slider(
            "Decision threshold", 0.30, 0.70, 0.50, 0.01,
            help="The assignment's default threshold is 0.50."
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

    feature_order = [
        "CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
        "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"
    ]
    customer = customer[feature_order]

    try:
        transformed = preprocessor.transform(customer)
        transformed = np.asarray(transformed, dtype=np.float32)
        probability = float(model.predict(transformed, verbose=0).reshape(-1)[0])
    except Exception as exc:
        st.error("Prediction failed. Check that app.py, model.keras and "
                 "preprocessor.pkl belong to the same trained project.")
        st.exception(exc)
        st.stop()

    st.divider()
    st.subheader("Prediction")
    metric_col1, metric_col2 = st.columns(2)
    metric_col1.metric("Estimated churn probability", f"{probability:.1%}")
    metric_col2.metric("Decision threshold", f"{threshold:.0%}")

    if probability >= threshold:
        st.error("Result: likely to LEAVE")
    else:
        st.success("Result: likely to STAY")

    st.progress(min(max(probability, 0.0), 1.0))
    st.caption(
        "The probability is the model's estimate, not a guarantee. "
        "Model performance depends on the quality and representativeness of its data."
    )

with st.expander("How does the prediction work?"):
    st.markdown(
        "1. The app collects the customer's ten input features.  \n"
        "2. It creates a one-row DataFrame with the training column names.  \n"
        "3. The saved preprocessor applies scaling and one-hot encoding.  \n"
        "4. The ANN estimates a churn probability between 0 and 1.  \n"
        "5. The probability is compared with the selected decision threshold."
    )
