import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np

# ---------------------------------------------------------
# Page configuration and theme
# ---------------------------------------------------------
st.set_page_config(
    page_title="Customer Churn Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .stApp { background: #0b1120; color: #e5e7eb; }
    [data-testid="stSidebar"] { background: #111827; border-right: 1px solid #263244; }
    [data-testid="stHeader"] { background: rgba(11,17,32,0.85); }
    .main-title { font-size: 2.15rem; font-weight: 750; color: #f8fafc; margin-bottom: .15rem; }
    .sub-title { color: #94a3b8; font-size: .98rem; margin-bottom: 1.3rem; }
    .section-title { color: #f8fafc; font-size: 1.25rem; font-weight: 650; margin: 1.2rem 0 .65rem 0; }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #172338, #111c2e);
        border: 1px solid #29384d; padding: 16px 18px; border-radius: 13px;
    }
    div[data-testid="stMetricLabel"] { color: #a9b8ca; }
    div[data-testid="stMetricValue"] { color: #f8fafc; }
    div[data-testid="stForm"] {
        background: #111c2e; border: 1px solid #29384d;
        padding: 20px; border-radius: 14px;
    }
    .insight-box {
        background: #172338; border: 1px solid #33445d;
        border-left: 4px solid #38bdf8; border-radius: 10px;
        padding: 15px 17px; margin: 8px 0 16px 0;
    }
    .small-muted { color: #94a3b8; font-size: .86rem; }
    h1, h2, h3 { color: #f8fafc !important; }
    .stButton button, .stDownloadButton button, [data-testid="stFormSubmitButton"] button {
        border-radius: 9px; font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------
# Load saved model artifacts
# ---------------------------------------------------------
@st.cache_resource
def load_artifacts():
    model_obj = joblib.load("churn_model.pkl")
    threshold_obj = joblib.load("churn_threshold.pkl")
    columns_obj = joblib.load("feature_columns.pkl")
    return model_obj, float(threshold_obj), list(columns_obj)

model, threshold, feature_columns = load_artifacts()

# ---------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------
st.sidebar.markdown("## 📊 Churn Intelligence")
st.sidebar.caption("Customer analytics & prediction")
st.sidebar.divider()
page = st.sidebar.radio(
    "NAVIGATION",
    ["Executive Dashboard", "Single Customer Prediction", "Batch Prediction"],
    label_visibility="visible"
)
st.sidebar.divider()
st.sidebar.caption("Machine Learning • XGBoost")
st.sidebar.caption(f"Decision threshold: {threshold:.2f}")

# ---------------------------------------------------------
# Shared helper functions
# ---------------------------------------------------------
def style_plot(ax):
    ax.set_facecolor("#172338")
    ax.figure.set_facecolor("#172338")
    ax.tick_params(colors="#cbd5e1", labelsize=9)
    ax.xaxis.label.set_color("#cbd5e1")
    ax.yaxis.label.set_color("#cbd5e1")
    ax.title.set_color("#f8fafc")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.grid(axis="x", color="#334155", alpha=0.45)
    ax.set_axisbelow(True)

def make_bar_chart(data, x_col, y_col, title, xlabel, ylabel="Churn rate (%)"):
    fig, ax = plt.subplots(figsize=(7, 3.4))
    bars = ax.barh(data[x_col].astype(str), data[y_col], color="#38bdf8")
    ax.set_title(title, loc="left", fontsize=12, fontweight="bold", pad=12)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("")
    style_plot(ax)
    ax.grid(axis="y", visible=False)
    for bar, value in zip(bars, data[y_col]):
        ax.text(value + max(data[y_col].max() * .015, .2),
                bar.get_y() + bar.get_height()/2, f"{value:.1f}%",
                va="center", color="#e2e8f0", fontsize=9)
    ax.set_xlim(0, max(data[y_col].max() * 1.18, 1))
    fig.tight_layout()
    return fig

def make_heatmap(pivot, title):
    values = pivot.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    fig.patch.set_facecolor("#172338")
    ax.set_facecolor("#172338")
    im = ax.imshow(values, cmap="YlOrRd", vmin=0, vmax=100, aspect="auto")
    ax.set_title(title, loc="left", color="#f8fafc", fontsize=12, fontweight="bold", pad=12)
    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([str(x) for x in pivot.columns], color="#cbd5e1", rotation=0)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([str(x) for x in pivot.index], color="#cbd5e1")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if np.isfinite(values[i, j]):
                ax.text(j, i, f"{values[i, j]:.1f}%", ha="center", va="center",
                        color="#111827" if values[i, j] < 55 else "#fff7ed", fontsize=9)
    cbar = fig.colorbar(im, ax=ax, fraction=.035, pad=.03)
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=8)
    cbar.set_label("Churn rate (%)", color="#cbd5e1")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    return fig

def churn_summary(data, group_col):
    return (data.groupby(group_col, dropna=False)["ChurnFlag"]
            .mean().mul(100).reset_index(name="ChurnRate")
            .sort_values("ChurnRate", ascending=False))

# ---------------------------------------------------------
# Executive Dashboard
# ---------------------------------------------------------
if page == "Executive Dashboard":
    st.markdown('<div class="main-title">📊 Customer Churn Intelligence Platform</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Executive overview • Customer behaviour • Revenue exposure</div>', unsafe_allow_html=True)

    # Dataset used for descriptive dashboard analytics
    @st.cache_data
    def load_dashboard_data():
        data = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
        data["TotalCharges"] = pd.to_numeric(data["TotalCharges"], errors="coerce")
        data["ChurnFlag"] = data["Churn"].map({"Yes": 1, "No": 0})
        data["TenureBucket"] = pd.cut(
            data["tenure"], bins=[-1, 12, 24, 36, 48, 100],
            labels=["0–12", "13–24", "25–36", "37–48", "49+"]
        )
        return data

    try:
        data = load_dashboard_data()
    except Exception as e:
        st.error("Dashboard dataset could not be loaded. Make sure the original Telco CSV is included beside app.py.")
        st.exception(e)
        st.stop()

    total_customers = len(data)
    churned = int(data["ChurnFlag"].sum())
    churn_rate = data["ChurnFlag"].mean() * 100
    total_mrr = data["MonthlyCharges"].sum()
    mrr_at_risk = data.loc[data["Churn"] == "Yes", "MonthlyCharges"].sum()
    revenue_at_risk_pct = (mrr_at_risk / total_mrr * 100) if total_mrr else 0

    st.markdown('<div class="section-title">Business at a glance</div>', unsafe_allow_html=True)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Customers", f"{total_customers:,}")
    k2.metric("Customer Churn Rate", f"{churn_rate:.2f}%", f"{churned:,} churned")
    k3.metric("Monthly Charges of Churned Customers", f"${mrr_at_risk:,.0f}")
    k4.metric("Share of Monthly Charges", f"{revenue_at_risk_pct:.2f}%")
    st.caption("Revenue exposure is estimated as the monthly charges of customers labelled as churned in the source dataset. It is a descriptive measure, not a forecast.")

    st.markdown('<div class="section-title">Customer churn analysis</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    contract_rates = churn_summary(data, "Contract")
    payment_rates = churn_summary(data, "PaymentMethod")
    tenure_rates = churn_summary(data, "TenureBucket")
    with c1:
        st.pyplot(make_bar_chart(contract_rates, "Contract", "ChurnRate", "Churn by contract type", "Churn rate (%)"), use_container_width=True)
    with c2:
        st.pyplot(make_bar_chart(payment_rates, "PaymentMethod", "ChurnRate", "Churn by payment method", "Churn rate (%)"), use_container_width=True)
    with c3:
        st.pyplot(make_bar_chart(tenure_rates, "TenureBucket", "ChurnRate", "Churn by tenure group", "Churn rate (%)"), use_container_width=True)

    st.markdown('<div class="section-title">Explore churn patterns</div>', unsafe_allow_html=True)
    h1, insight, h2 = st.columns([1, .85, 1])
    with h1:
        contract_tenure = (data.pivot_table(index="TenureBucket", columns="Contract",
                         values="ChurnFlag", aggfunc="mean") * 100)
        st.pyplot(make_heatmap(contract_tenure, "Contract × tenure"), use_container_width=True)
    with insight:
        st.markdown('<div class="insight-box"><b>🔎 Key insight</b><br><br>Month-to-month customers and customers in their first year show notably higher churn. Review early customer experience and contract incentives.<br><br><b>🎯 Suggested action</b><br>Offer onboarding support and suitable contract options to customers with short tenure.</div>', unsafe_allow_html=True)
    with h2:
        contract_internet = (data.pivot_table(index="InternetService", columns="Contract",
                           values="ChurnFlag", aggfunc="mean") * 100)
        st.pyplot(make_heatmap(contract_internet, "Contract × internet service"), use_container_width=True)

    st.markdown('<div class="section-title">Monthly revenue exposure</div>', unsafe_allow_html=True)
    r1, r2, r3 = st.columns(3)
    revenue_contract = (data[data["Churn"] == "Yes"].groupby("Contract")["MonthlyCharges"].sum()
                        .sort_values(ascending=True).reset_index(name="MRR"))
    revenue_tenure = (data[data["Churn"] == "Yes"].groupby("TenureBucket")["MonthlyCharges"].sum()
                      .sort_values(ascending=True).reset_index(name="MRR"))
    revenue_payment = (data[data["Churn"] == "Yes"].groupby("PaymentMethod")["MonthlyCharges"].sum()
                       .sort_values(ascending=True).reset_index(name="MRR"))

    def revenue_plot(frame, label, title):
        fig, ax = plt.subplots(figsize=(7, 3.3))
        bars = ax.barh(frame[label].astype(str), frame["MRR"], color="#60a5fa")
        ax.set_title(title, loc="left", color="#f8fafc", fontsize=12, fontweight="bold", pad=12)
        ax.set_xlabel("Monthly charges ($)")
        style_plot(ax)
        ax.grid(axis="y", visible=False)
        for bar, val in zip(bars, frame["MRR"]):
            ax.text(val + max(frame["MRR"].max() * .015, 1), bar.get_y()+bar.get_height()/2,
                    f"${val:,.0f}", va="center", color="#e2e8f0", fontsize=8)
        ax.set_xlim(0, frame["MRR"].max() * 1.22 if len(frame) else 1)
        fig.tight_layout()
        return fig

    with r1:
        st.pyplot(revenue_plot(revenue_contract, "Contract", "Monthly charges by contract"), use_container_width=True)
    with r2:
        st.pyplot(revenue_plot(revenue_tenure, "TenureBucket", "Monthly charges by tenure"), use_container_width=True)
    with r3:
        st.pyplot(revenue_plot(revenue_payment, "PaymentMethod", "Monthly charges by payment method"), use_container_width=True)

    st.markdown('<div class="small-muted">Source: IBM Telco Customer Churn sample dataset • Dashboard figures are calculated from the source records.</div>', unsafe_allow_html=True)

# ---------------------------------------------------------
# Single Customer Prediction (existing model workflow retained)
# ---------------------------------------------------------
elif page == "Single Customer Prediction":
    st.markdown('<div class="main-title">👤 Single Customer Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Enter a customer profile to estimate churn probability.</div>', unsafe_allow_html=True)

    with st.form("customer_form"):
        left, right = st.columns(2)
        with left:
            gender = st.selectbox("Gender", ["Male", "Female"])
            senior = st.selectbox("Senior Citizen", [0, 1])
            partner = st.selectbox("Partner", ["Yes", "No"])
            dependents = st.selectbox("Dependents", ["Yes", "No"])
            tenure = st.slider("Tenure (Months)", 0, 72, 12)
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            internet = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
            online_backup = st.selectbox("Online Backup", ["Yes", "No", "No internet service"])
        with right:
            device = st.selectbox("Device Protection", ["Yes", "No", "No internet service"])
            tech = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
            tv = st.selectbox("Streaming TV", ["Yes", "No", "No internet service"])
            movies = st.selectbox("Streaming Movies", ["Yes", "No", "No internet service"])
            contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            payment = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)"
            ])
            monthly = st.number_input("Monthly Charges", min_value=0.0, value=70.0)
            total = st.number_input("Total Charges", min_value=0.0, value=840.0)
        submitted = st.form_submit_button("🔍 Predict Churn", use_container_width=True)

    if submitted:
        customer = pd.DataFrame([{
            "gender": gender, "SeniorCitizen": senior, "Partner": partner,
            "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
            "MultipleLines": multiple, "InternetService": internet,
            "OnlineSecurity": online_security, "OnlineBackup": online_backup,
            "DeviceProtection": device, "TechSupport": tech, "StreamingTV": tv,
            "StreamingMovies": movies, "Contract": contract,
            "PaperlessBilling": paperless, "PaymentMethod": payment,
            "MonthlyCharges": monthly, "TotalCharges": total
        }], columns=feature_columns)
        probability = model.predict_proba(customer)[0, 1]
        st.markdown("### Prediction result")
        a, b = st.columns(2)
        a.metric("Churn probability", f"{probability:.2%}")
        b.metric("Decision threshold", f"{threshold:.2f}")
        st.progress(float(probability))
        if probability >= threshold:
            st.error("High risk: the model predicts that this customer is likely to churn.")
        else:
            st.success("Lower risk: the model predicts that this customer is likely to stay.")

# ---------------------------------------------------------
# Batch Prediction (existing workflow retained + churn rate KPI)
# ---------------------------------------------------------
elif page == "Batch Prediction":
    st.markdown('<div class="main-title">📁 Batch Customer Prediction</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-title">Upload a CSV containing the 19 required customer input features.</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload customer CSV", type=["csv"])

    if uploaded_file is not None:
        try:
            batch_data = pd.read_csv(uploaded_file)
            st.markdown("### Uploaded data preview")
            st.dataframe(batch_data.head(10), use_container_width=True)
            st.caption(f"{len(batch_data):,} customer records detected.")
            if st.button("🚀 Predict all customers", type="primary", use_container_width=True):
                missing_columns = [col for col in feature_columns if col not in batch_data.columns]
                if missing_columns:
                    st.error(f"Missing required columns: {missing_columns}")
                elif batch_data.empty:
                    st.warning("The uploaded CSV has no customer rows.")
                else:
                    customer_data = batch_data[feature_columns].copy()
                    customer_data["TotalCharges"] = pd.to_numeric(
                    customer_data["TotalCharges"], errors="coerce")
                    probabilities = model.predict_proba(customer_data)[:, 1]
                    results = batch_data.copy()
                    results["Churn_Probability"] = probabilities
                    results["Churn_Prediction"] = np.where(probabilities >= threshold, "Yes", "No")
                    predicted_churn = int((results["Churn_Prediction"] == "Yes").sum())
                    predicted_rate = predicted_churn / len(results) * 100

                    st.success("Batch prediction completed!")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Total customers", f"{len(results):,}")
                    m2.metric("Predicted churn customers", f"{predicted_churn:,}")
                    m3.metric("Predicted churn rate", f"{predicted_rate:.2f}%")
                    st.dataframe(results, use_container_width=True)
                    csv = results.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download prediction results",
                        data=csv,
                        file_name="churn_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )
        except Exception as e:
            st.error(f"Could not read or process this CSV: {e}")
