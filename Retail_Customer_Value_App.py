
import streamlit as st
import pandas as pd
import numpy as np
from pathlib import Path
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
    "using the Online Retail dataset and a Random Forest model."
)

@st.cache_data
def load_and_train():

    if Path("Online_Retail.xlsx").exists():
        raw = pd.read_excel("Online_Retail.xlsx")
    elif Path("Online_Retail.csv").exists():
        raw = pd.read_csv("Online_Retail.csv", encoding="latin1")
    else:
        raise FileNotFoundError(
            "Please upload Online_Retail.xlsx or Online_Retail.csv "
            "to the GitHub repository."
        )

    raw.columns = raw.columns.str.strip().str.upper()

    raw = raw.rename(columns={
        "INVOICENO": "INVOICE_NO",
        "STOCKCODE": "STOCK_CODE",
        "INVOICEDATE": "INVOICE_DATE",
        "UNITPRICE": "UNIT_PRICE",
        "CUSTOMERID": "CUSTOMER_ID"
    })

    required = [
        "INVOICE_NO", "QUANTITY", "INVOICE_DATE",
        "UNIT_PRICE", "CUSTOMER_ID"
    ]

    for col in required:
        if col not in raw.columns:
            raise ValueError(f"Missing dataset column: {col}")

    raw["INVOICE_DATE"] = pd.to_datetime(
        raw["INVOICE_DATE"], errors="coerce"
    )

    raw["QUANTITY"] = pd.to_numeric(
        raw["QUANTITY"], errors="coerce"
    )

    raw["UNIT_PRICE"] = pd.to_numeric(
        raw["UNIT_PRICE"], errors="coerce"
    )

    raw["CUSTOMER_ID"] = pd.to_numeric(
        raw["CUSTOMER_ID"], errors="coerce"
    )

    raw = raw.dropna(subset=required)

    # Remove cancelled and invalid transactions
    raw = raw[
        (~raw["INVOICE_NO"].astype(str).str.startswith("C")) &
        (raw["QUANTITY"] > 0) &
        (raw["QUANTITY"] <= 10000) &
        (raw["UNIT_PRICE"] > 0)
    ].copy()

    raw["TOTAL_AMOUNT"] = (
        raw["QUANTITY"] * raw["UNIT_PRICE"]
    )

    # Customer-level feature extraction
    customers = raw.groupby("CUSTOMER_ID").agg(
        LAST_PURCHASE_DATE=("INVOICE_DATE", "max"),
        TOTAL_ORDERS=("INVOICE_NO", "nunique"),
        TOTAL_QUANTITY=("QUANTITY", "sum"),
        TOTAL_REVENUE=("TOTAL_AMOUNT", "sum"),
        AVG_UNIT_PRICE=("UNIT_PRICE", "mean")
    ).reset_index()

    reference_date = customers["LAST_PURCHASE_DATE"].max()

    customers["RECENCY"] = (
        reference_date - customers["LAST_PURCHASE_DATE"]
    ).dt.days

    # Define high-value customers using median revenue
    threshold = customers["TOTAL_REVENUE"].median()

    customers["HIGH_VALUE"] = (
        customers["TOTAL_REVENUE"] > threshold
    ).astype(int)

    features = [
        "RECENCY",
        "TOTAL_ORDERS",
        "TOTAL_QUANTITY",
        "AVG_UNIT_PRICE"
    ]

    X = customers[features]
    y = customers["HIGH_VALUE"]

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

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results = pd.DataFrame({
        "CUSTOMER_ID": customers.loc[
            X_test.index, "CUSTOMER_ID"
        ].values,
        "ACTUAL_CLASS": y_test.values,
        "PREDICTED_CLASS": predictions,
        "HIGH_VALUE_PROBABILITY": probabilities
    })

    results["PREDICTED_LABEL"] = results[
        "PREDICTED_CLASS"
    ].map({
        0: "REGULAR_VALUE",
        1: "HIGH_VALUE"
    })

    results["ACTUAL_LABEL"] = results[
        "ACTUAL_CLASS"
    ].map({
        0: "REGULAR_VALUE",
        1: "HIGH_VALUE"
    })

    return customers, results, accuracy_score(y_test, predictions)


try:
    customers, df, accuracy = load_and_train()
except Exception as e:
    st.error(f"Unable to load or process the dataset: {e}")
    st.stop()

# Dashboard metrics
st.markdown("### 📊 Model Information")

col1, col2, col3, col4 = st.columns(4)

high_value = (df["PREDICTED_LABEL"] == "HIGH_VALUE").sum()
regular_value = (df["PREDICTED_LABEL"] == "REGULAR_VALUE").sum()

col1.metric("Total Customers", len(customers))
col2.metric("High Value Customers", int(high_value))
col3.metric("Regular Value Customers", int(regular_value))
col4.metric("Model Accuracy", f"{accuracy:.2%}")

# Customer distribution
st.markdown("### 👥 Customer Value Distribution")

distribution = df["PREDICTED_LABEL"].value_counts()

st.bar_chart(distribution)

# Probability distribution
st.markdown("### 📈 High Value Customer Probability")

st.line_chart(
    df["HIGH_VALUE_PROBABILITY"].sort_values().reset_index(drop=True)
)

# Customer search
st.markdown("### 🔎 Customer Prediction")

customer_id = st.number_input(
    "Enter Customer ID",
    min_value=int(df["CUSTOMER_ID"].min()),
    max_value=int(df["CUSTOMER_ID"].max()),
    value=int(df["CUSTOMER_ID"].iloc[0]),
    step=1
)

customer = df[df["CUSTOMER_ID"] == customer_id]

if not customer.empty:
    row = customer.iloc[0]

    c1, c2, c3 = st.columns(3)

    c1.metric("Prediction", row["PREDICTED_LABEL"])
    c2.metric(
        "High Value Probability",
        f"{row['HIGH_VALUE_PROBABILITY']:.2%}"
    )
    c3.metric("Actual Class", row["ACTUAL_LABEL"])
else:
    st.warning("Customer ID not found in the test predictions.")

# Prediction table
st.markdown("### 📋 Prediction Results")

st.dataframe(df, use_container_width=True, height=400)

# Project summary
st.markdown("### 📝 Project Summary")

st.write("""
- **Dataset:** Online Retail Dataset
- **Problem Type:** Binary Classification
- **Algorithm:** Random Forest Classifier
- **Features:** Recency, Total Orders, Total Quantity and Average Unit Price
- **Target:** Regular Value / High Value
- **Platform:** Python and Streamlit
""")

st.success("Customer value prediction dashboard is running successfully!")
