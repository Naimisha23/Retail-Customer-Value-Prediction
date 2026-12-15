
import streamlit as st
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ---------------- PAGE CONFIG ----------------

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

# Dataset must be in the same GitHub repository folder
DATA_FILE = Path(__file__).parent / "Online_Retail.csv.gz"


# ---------------- LOAD DATASET ----------------

@st.cache_data(show_spinner=False)
def load_and_process_data():

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_FILE.name}. "
            "Upload Online_Retail.csv.gz to your GitHub repository."
        )

    if DATA_FILE.stat().st_size == 0:
        raise ValueError("Dataset file is empty.")

    # Read actual GZIP-compressed CSV
    df = pd.read_csv(
        DATA_FILE,
        compression="gzip",
        encoding="ISO-8859-1",
        low_memory=False
    )

    if df.empty:
        raise ValueError("Dataset contains no records.")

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

    # Convert data types
    df["QUANTITY"] = pd.to_numeric(
        df["QUANTITY"], errors="coerce"
    )

    df["UNITPRICE"] = pd.to_numeric(
        df["UNITPRICE"], errors="coerce"
    )

    df["CUSTOMERID"] = pd.to_numeric(
        df["CUSTOMERID"], errors="coerce"
    )

    df["INVOICEDATE"] = pd.to_datetime(
        df["INVOICEDATE"],
        errors="coerce",
        dayfirst=True
    )

    # Remove invalid records
    df = df.dropna(
        subset=[
            "INVOICENO",
            "QUANTITY",
            "UNITPRICE",
            "INVOICEDATE",
            "CUSTOMERID"
        ]
    ).copy()

    # Remove cancelled and invalid transactions
    df = df[
        (~df["INVOICENO"].astype(str).str.startswith("C"))
        & (df["QUANTITY"] > 0)
        & (df["QUANTITY"] <= 10000)
        & (df["UNITPRICE"] > 0)
    ].copy()

    if df.empty:
        raise ValueError("No valid sales records found.")

    # Calculate transaction revenue
    df["TOTAL_AMOUNT"] = (
        df["QUANTITY"] * df["UNITPRICE"]
    )

    # Customer-level aggregation
    reference_date = df["INVOICEDATE"].max()

    customers = df.groupby("CUSTOMERID").agg(
        LAST_PURCHASE_DATE=("INVOICEDATE", "max"),
        TOTAL_ORDERS=("INVOICENO", "nunique"),
        TOTAL_QUANTITY=("QUANTITY", "sum"),
        TOTAL_REVENUE=("TOTAL_AMOUNT", "sum"),
        AVG_UNIT_PRICE=("UNITPRICE", "mean")
    ).reset_index()

    # Recency calculation
    customers["RECENCY"] = (
        reference_date - customers["LAST_PURCHASE_DATE"]
    ).dt.days

    # Customer value classification
    revenue_threshold = customers["TOTAL_REVENUE"].median()

    customers["ACTUAL_CLASS"] = (
        customers["TOTAL_REVENUE"] > revenue_threshold
    ).astype(int)

    if customers["ACTUAL_CLASS"].nunique() < 2:
        raise ValueError(
            "Dataset does not contain two customer classes."
        )

    return customers, revenue_threshold


# ---------------- MAIN APPLICATION ----------------

try:

    with st.spinner("Loading and processing dataset..."):
        customers, revenue_threshold = load_and_process_data()

    features = [
        "RECENCY",
        "TOTAL_ORDERS",
        "TOTAL_QUANTITY",
        "AVG_UNIT_PRICE"
    ]

    X = customers[features]
    y = customers["ACTUAL_CLASS"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    with st.spinner("Training Random Forest model..."):
        model.fit(X_train, y_train)

    # Model evaluation
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Predict all customers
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

    st.success("Dataset loaded and model trained successfully!")

    # ---------------- MODEL INFORMATION ----------------

    st.markdown("## 📊 Model Information")

    col1, col2, col3, col4 = st.columns(4)

    high_value = (
        customers["PREDICTED_LABEL"] == "HIGH_VALUE"
    ).sum()

    regular_value = (
        customers["PREDICTED_LABEL"] == "REGULAR_VALUE"
    ).sum()

    col1.metric("Total Customers", len(customers))
    col2.metric("High Value Customers", high_value)
    col3.metric("Regular Value Customers", regular_value)
    col4.metric("Model Accuracy", f"{accuracy:.2%}")

    st.caption(
        f"Revenue threshold: {revenue_threshold:,.2f}"
    )

    # ---------------- DISTRIBUTION ----------------

    st.markdown("## 👥 Customer Value Distribution")

    distribution = (
        customers["PREDICTED_LABEL"]
        .value_counts()
        .rename_axis("Customer Type")
        .reset_index(name="Customers")
    )

    st.bar_chart(
        distribution.set_index("Customer Type")
    )

    # ---------------- PROBABILITY ----------------

    st.markdown("## 📈 High Value Customer Probability")

    st.line_chart(
        customers["HIGH_VALUE_PROBABILITY"]
        .sort_values()
        .reset_index(drop=True)
    )

    # ---------------- CUSTOMER SEARCH ----------------

    st.markdown("## 🔎 Customer Prediction")

    customer_ids = sorted(
        customers["CUSTOMERID"].astype(int).unique().tolist()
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

        c1.metric("Prediction", row["PREDICTED_LABEL"])

        c2.metric(
            "High Value Probability",
            f"{row['HIGH_VALUE_PROBABILITY']:.2%}"
        )

        c3.metric("Actual Class", row["ACTUAL_LABEL"])

    # ---------------- RESULTS TABLE ----------------

    st.markdown("## 📋 Prediction Results")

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
        "ACTUAL_LABEL": "ACTUAL_CLASS"
    })

    st.dataframe(
        results,
        use_container_width=True,
        height=400
    )

    # Download predictions
    csv = results.to_csv(index=False).encode("utf-8")

    st.download_button(
        "📥 Download Prediction Results",
        data=csv,
        file_name="Customer_Predictions.csv",
        mime="text/csv"
    )

    # ---------------- PROJECT SUMMARY ----------------

    st.markdown("## 📝 Project Summary")

    st.write("""
    **Dataset:** Online Retail Dataset

    **Problem Type:** Binary Classification

    **Model:** Random Forest Classifier

    **Features:** Recency, Total Orders, Total Quantity,
    Average Unit Price

    **Prediction Classes:** Regular Value / High Value

    **Platform:** Python and Streamlit Community Cloud
    """)

    st.success(
        "Customer value prediction dashboard is running successfully!"
    )

except Exception as e:

    st.error("Unable to load or process the dataset.")

    st.exception(e)
