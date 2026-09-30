import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Retail Customer Value Prediction",
    page_icon="🛍️",
    layout="wide"
)

st.title("🛍️ Retail Customr Value Prediction")
st.subheader("Snowflake + Random Forest Classification")

st.write(
    "This application displays customer value predictions generated "
    "using a Random Forest Classifier trained on the Online Retail dataset."
)

# Snowflake connection
conn = st.connection("snowflake")

# Load prediction results
df = conn.query("""
    SELECT
        CUSTOMER_ID,
        ACTUAL_CLASS,
        PREDICTED_CLASS,
        HIGH_VALUE_PROBABILITY,
        PREDICTED_LABEL
    FROM ONLINE_RETAIL_DB.RETAIL_SCHEMA.ML_PREDICTIONS
""", ttl=0)

# -----------------------------
# Project information
# -----------------------------

st.markdown("### 📊 Model Information")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Total Customers", len(df))

with col2:
    high_value = (df["PREDICTED_LABEL"] == "HIGH_VALUE").sum()
    st.metric("High Value Customers", high_value)

with col3:
    regular_value = (df["PREDICTED_LABEL"] == "REGULAR_VALUE").sum()
    st.metric("Regular Value Customers", regular_value)

with col4:
    st.metric("Model Accuracy", "92.17%")

# -----------------------------
# Customer distribution
# -----------------------------

st.markdown("### 👥 Customer Value Distribution")

distribution = (
    df["PREDICTED_LABEL"]
    .value_counts()
    .rename_axis("Customer Type")
    .reset_index(name="Customers")
)

st.bar_chart(
    distribution.set_index("Customer Type")
)

# -----------------------------
# Probability distribution
# -----------------------------

st.markdown("### 📈 High Value Customer Probability")

st.line_chart(
    df["HIGH_VALUE_PROBABILITY"].sort_values().reset_index(drop=True)
)

# -----------------------------
# Customer search
# -----------------------------

st.markdown("### 🔎 Customer Prediction")

customer_id = st.number_input(
    "Enter Customer ID",
    min_value=int(df["CUSTOMER_ID"].min()),
    max_value=int(df["CUSTOMER_ID"].max()),
    value=int(df["CUSTOMER_ID"].iloc[0]),
    step=1
)

customer = df[df["CUSTOMER_ID"] == customer_id]

if len(customer) > 0:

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
            str(row["ACTUAL_CLASS"])
        )

else:
    st.warning("Customer ID not found.")

# -----------------------------
# Prediction table
# -----------------------------

st.markdown("### 📋 Prediction Results")

st.dataframe(
    df,
    use_container_width=True,
    height=400
)

# -----------------------------
# Project summary
# -----------------------------

st.markdown("### 📝 Project Summary")

st.write("""
**Dataset:** Online Retail Dataset  
**Problem Type:** Classification  
**Model:** Random Forest Classifier  
**Model Accuracy:** 92.17%  
**Prediction Classes:** Regular Value / High Value  
**Platform:** Snowflake
""")

st.success(
    "Customer value prediction dashboard is running successfully!"
)