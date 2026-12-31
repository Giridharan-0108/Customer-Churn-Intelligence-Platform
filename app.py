
import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Customer Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

model = joblib.load("churn_model.pkl")
threshold = joblib.load("churn_threshold.pkl")
feature_columns = joblib.load("feature_columns.pkl")

st.title("📊 Customer Churn Intelligence Platform")

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select Page",
    [
        "Executive Dashboard",
        "Single Customer Prediction",
        "Batch Prediction"
    ]
)

if page == "Executive Dashboard":

    st.header("Executive Dashboard")
    st.success("Model Loaded Successfully!")

    col1, col2 = st.columns(2)
    col1.metric("Total Input Features", len(feature_columns))
    col2.metric("Prediction Threshold", threshold)

elif page == "Single Customer Prediction":

    st.header("Single Customer Churn Prediction")

    with st.form("customer_form"):

        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1])
        partner = st.selectbox("Partner", ["Yes", "No"])
        dependents = st.selectbox("Dependents", ["Yes", "No"])
        tenure = st.slider("Tenure (Months)", 0, 72, 12)
        phone = st.selectbox("Phone Service", ["Yes", "No"])

        multiple = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        internet = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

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
            "Paperless Billing", ["Yes", "No"]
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

        monthly = st.number_input(
            "Monthly Charges", min_value=0.0, value=70.0
        )

        total = st.number_input(
            "Total Charges", min_value=0.0, value=840.0
        )

        submitted = st.form_submit_button("Predict Churn")

    if submitted:

        customer = pd.DataFrame([{
            "gender": gender,
            "SeniorCitizen": senior,
            "Partner": partner,
            "Dependents": dependents,
            "tenure": tenure,
            "PhoneService": phone,
            "MultipleLines": multiple,
            "InternetService": internet,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device,
            "TechSupport": tech,
            "StreamingTV": tv,
            "StreamingMovies": movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment,
            "MonthlyCharges": monthly,
            "TotalCharges": total
        }], columns=feature_columns)

        probability = model.predict_proba(customer)[0, 1]

        st.subheader("Prediction Result")
        st.metric("Churn Probability", f"{probability:.2%}")

        if probability >= threshold:
            st.error("High Risk: Customer is likely to Churn!")
        else:
            st.success("Low Risk: Customer is likely to Stay.")

elif page == "Batch Prediction":

    st.header("Batch Customer Churn Prediction")

    st.write("Upload a CSV file containing the 19 customer input features.")

    uploaded_file = st.file_uploader(
        "Upload Customer CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        batch_data = pd.read_csv(uploaded_file)

        st.write("Uploaded Data Preview")
        st.dataframe(batch_data.head())

        if st.button("Predict All Customers"):

            missing_columns = [
                col for col in feature_columns
                if col not in batch_data.columns
            ]

            if missing_columns:
                st.error(
                    f"Missing columns: {missing_columns}"
                )

            else:
                customer_data = batch_data[feature_columns].copy()

                probabilities = model.predict_proba(
                    customer_data
                )[:, 1]

                results = batch_data.copy()

                results["Churn_Probability"] = probabilities
                results["Churn_Prediction"] = [
                    "Yes" if p >= threshold else "No"
                    for p in probabilities
                ]

                st.success("Batch Prediction Completed!")

                st.metric(
                    "Total Customers",
                    len(results)
                )

                st.metric(
                    "Predicted Churn Customers",
                    (results["Churn_Prediction"] == "Yes").sum()
                )

                st.dataframe(results)

                csv = results.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Download Prediction Results",
                    data=csv,
                    file_name="churn_predictions.csv",
                    mime="text/csv"
                )
