
import streamlit as st
import pandas as pd
import joblib

# ---------------------------------
# PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide"
)

# ---------------------------------
# LOAD MODEL
# ---------------------------------

@st.cache_resource
def load_model():
    return joblib.load("customer_churn_model.pkl")

try:
    model = load_model()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

# ---------------------------------
# CUSTOM CSS
# ---------------------------------

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

h1 {
    color: #172554;
}

.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 10px;
    height: 45px;
    width: 100%;
    font-weight: bold;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------
# WEBSITE HEADER
# ---------------------------------

st.title("📊 Customer Churn Prediction")

st.write(
    "Predict whether a customer is likely to leave "
    "the telecom company using Machine Learning."
)

st.divider()

# ---------------------------------
# CUSTOMER INFORMATION FORM
# ---------------------------------

st.subheader("👤 Customer Information")

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    with col1:
        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        senior = st.selectbox(
            "Senior Citizen",
            [0, 1]
        )

        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=100,
            value=12
        )

        phone = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

    with col2:
        multiple = st.selectbox(
            "Multiple Lines",
            ["Yes", "No", "No phone service"]
        )

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

    with col3:
        tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    st.divider()

    col4, col5 = st.columns(2)

    with col4:
        monthly = st.number_input(
            "Monthly Charges",
            min_value=0.0,
            value=70.0
        )

    with col5:
        total = st.number_input(
            "Total Charges",
            min_value=0.0,
            value=840.0
        )

    submitted = st.form_submit_button(
        "🔍 Predict Customer Churn"
    )

# ---------------------------------
# PREDICTION
# ---------------------------------

if submitted:

    customer_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": tech,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly,
        "TotalCharges": total
    }])

    try:
        prediction = model.predict(customer_data)[0]
        probability = model.predict_proba(customer_data)[0][1]

        st.divider()
        st.subheader("📈 Prediction Result")

        col1, col2 = st.columns(2)

        with col1:
            if prediction == 1:
                st.error("⚠️ Customer is likely to Churn")
            else:
                st.success("✅ Customer is likely to Stay")

        with col2:
            st.metric(
                "Churn Probability",
                f"{probability * 100:.2f}%"
            )

        st.progress(float(probability))

        if prediction == 1:
            st.warning(
                "Recommendation: The company can consider "
                "offering personalized discounts or support "
                "to retain this customer."
            )
        else:
            st.info(
                "Recommendation: Continue providing "
                "good service and customer support."
            )

        with st.expander("View customer input"):
            st.dataframe(customer_data, use_container_width=True)

    except Exception as e:
        st.error(f"Prediction failed: {e}")

# ---------------------------------
# FOOTER
# ---------------------------------

st.divider()

st.caption(
    "Customer Churn Prediction | Machine Learning Project"
)
