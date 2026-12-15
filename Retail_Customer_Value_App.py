
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

st.set_page_config(
    page_title="Retail Customer Value Prediction",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Retail Customer Value Prediction")
st.subheader("Machine Learning using Random Forest")

st.write(
    "This application identifies high-value customers "
    "using historical Online Retail transaction data."
)

DATA_FILE = "Online_Retail.xlsx"


@st.cache_data
def load_and_process_data():

    df = pd.read_csv(
    "C:\Users\nandi\OneDrive\Online Retail.csv.gz",
    compression="gzip",
    encoding="ISO-8859-1"
)

    df.columns = df.columns.str.strip().str.upper()

    required = [
        "INVOICENO",
        "QUANTITY",
        "INVOICEDATE",
        "UNITPRICE",
        "CUSTOMERID"
    ]

    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["QUANTITY"] = pd.to_numeric(
        df["QUANTITY"], errors="coerce"
    )

    df["UNITPRICE"] = pd.to_numeric(
        df["UNITPRICE"], errors="coerce"
    )

    df["INVOICEDATE"] = pd.to_datetime(
        df["INVOICEDATE"], errors="coerce", dayfirst=True
    )

    df["CUSTOMERID"] = pd.to_numeric(
        df["CUSTOMERID"], errors="coerce"
    )

    df = df.dropna(
        subset=[
            "INVOICENO",
            "QUANTITY",
            "INVOICEDATE",
            "UNITPRICE",
            "CUSTOMERID"
        ]
    )

    df = df[
        (~df["INVOICENO"].astype(str).str.startswith("C"))
        & (df["QUANTITY"] > 0)
        & (df["QUANTITY"] <= 10000)
        & (df["UNITPRICE"] > 0)
    ]

    df["TOTAL_AMOUNT"] = (
        df["QUANTITY"] * df["UNITPRICE"]
    )

    reference_date = df["INVOICEDATE"].max()

    customers = df.groupby("CUSTOMERID").agg(
        LAST_PURCHASE_DATE=("INVOICEDATE", "max"),
        TOTAL_ORDERS=("INVOICENO", "nunique"),
        TOTAL_QUANTITY=("QUANTITY", "sum"),
        TOTAL_REVENUE=("TOTAL_AMOUNT", "sum"),
        AVG_UNIT_PRICE=("UNITPRICE", "mean")
    ).reset_index()

    customers["RECENCY"] = (
        reference_date - customers["LAST_PURCHASE_DATE"]
    ).dt.days

    revenue_threshold = customers["TOTAL_REVENUE"].median()

    customers["ACTUAL_CLASS"] = (
        customers["TOTAL_REVENUE"] > revenue_threshold
    ).astype(int)

    return customers, revenue_threshold


try:

    with st.spinner("Loading dataset and processing customer data..."):
        customers, revenue_threshold = load_and_process_data()

    features = [
        "RECENCY",
        "TOTAL_ORDERS",
        "TOTAL_QUANTITY",
        "AVG_UNIT_PRICE"
    ]

    X = customers[features]
    y = customers["ACTUAL_CLASS"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    with st.spinner("Training Random Forest model..."):
        model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    customers["PREDICTED_CLASS"] = model.predict(X)

    customers["HIGH_VALUE_PROBABILITY"] = (
        model.predict_proba(X)[:, 1]
    )

    customers["PREDICTED_LABEL"] = (
        customers["PREDICTED_CLASS"].map({
            0: "REGULAR_VALUE",
            1: "HIGH_VALUE"
        })
    )

    customers["ACTUAL_LABEL"] = (
        customers["ACTUAL_CLASS"].map({
            0: "REGULAR_VALUE",
            1: "HIGH_VALUE"
        })
    )

    st.success("Dataset processed and model trained successfully!")

    # Model information

    st.markdown("### 📊 Model Information")

    col1, col2, col3, col4 = st.columns(4)

    high_value = (
        customers["PREDICTED_LABEL"] == "HIGH_VALUE"
    ).sum()

    regular_value = (
        customers["PREDICTED_LABEL"] == "REGULAR_VALUE"
    ).sum()

    with col1:
        st.metric("Total Customers", len(customers))

    with col2:
        st.metric("High Value Customers", high_value)

    with col3:
        st.metric("Regular Value Customers", regular_value)

    with col4:
        st.metric("Model Accuracy", f"{accuracy:.2%}")

    st.caption(
        f"Revenue threshold: {revenue_threshold:,.2f}"
    )

    # Customer distribution

    st.markdown("### 👥 Customer Value Distribution")

    distribution = (
        customers["PREDICTED_LABEL"]
        .value_counts()
        .rename_axis("Customer Type")
        .reset_index(name="Customers")
    )

    st.bar_chart(
        distribution.set_index("Customer Type")
    )

    # Probability distribution

    st.markdown("### 📈 High Value Customer Probability")

    st.line_chart(
        customers["HIGH_VALUE_PROBABILITY"]
        .sort_values()
        .reset_index(drop=True)
    )

    # Customer search

    st.markdown("### 🔎 Customer Prediction")

    customer_ids = sorted(
        customers["CUSTOMERID"].astype(int).unique()
    )

    customer_id = st.selectbox(
        "Select Customer ID",
        customer_ids
    )

    customer = customers[
        customers["CUSTOMERID"] == customer_id
    ]

    if not customer.empty:

        row = customer.iloc[0]

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "Prediction",
                row["PREDICTED_LABEL"]
            )

        with c2:
            st.metric(
                "High Value Probability",
                f"{row['HIGH_VALUE_PROBABILITY']:.2%}"
            )

        with c3:
            st.metric(
                "Actual Class",
                row["ACTUAL_LABEL"]
            )

    # Prediction results

    st.markdown("### 📋 Prediction Results")

    results = customers[
        [
            "CUSTOMERID",
            "ACTUAL_LABEL",
            "PREDICTED_LABEL",
            "HIGH_VALUE_PROBABILITY",
            "TOTAL_ORDERS",
            "TOTAL_QUANTITY",
            "TOTAL_REVENUE"
        ]
    ].copy()

    results = results.rename(columns={
        "CUSTOMERID": "CUSTOMER_ID",
        "ACTUAL_LABEL": "ACTUAL_CLASS",
        "PREDICTED_LABEL": "PREDICTED_LABEL"
    })

    st.dataframe(
        results,
        use_container_width=True,
        height=400
    )

    # Project summary

    st.markdown("### 📝 Project Summary")

    st.write("""
    **Dataset:** Online Retail Dataset

    **Problem Type:** Binary Classification

    **Model:** Random Forest Classifier

    **Features:** Recency, Total Orders, Total Quantity, Average Unit Price

    **Prediction Classes:** Regular Value / High Value

    **Platform:** Python and Streamlit Community Cloud
    """)

    st.success(
        "Customer value prediction dashboard is running successfully!"
    )

except Exception as e:

    st.error("Unable to load or process the dataset.")

    st.exception(e)
