# Retail Customer Value Prediction


An end-to-end Machine Learning project built using **Snowflake** and the **Online Retail Dataset**.  
The project classifies customers into **Regular Value** and **High Value** customers using a Random Forest Classifier.

## 📌 Project Overview

This project demonstrates a complete ML workflow in Snowflake:

- Data loading and preprocessing
- Exploratory data analysis
- Feature engineering
- Customer-level dataset creation
- Machine Learning model training
- Model evaluation
- Customer value prediction
- Interactive Streamlit application deployment

## 📊 Dataset

**Dataset:** Online Retail Dataset  
**Source:** UCI Machine Learning Repository

Dataset Link:  
https://www.archive.ics.uci.edu/dataset/352/online%2Bretail

The dataset contains transactional data from an online retail store, including invoices, products, quantities, prices, customers, and countries.

## 🤖 Machine Learning

**Problem Type:** Classification

**Model Used:** Random Forest Classifier

The model classifies customers into:

- `0` → Regular Value
- `1` → High Value

### Model Performance

**Accuracy: 92.17%**

The model was evaluated using a train-test split and confusion matrix.

### Important Features

The main features used for prediction include:

- Recency
- Total Orders
- Total Quantity
- Total Revenue
- Average Unit Price

## ❄️ Snowflake Workflow

The project was implemented using Snowflake for data storage, processing, analysis, and application deployment.

### Workflow

```text
Online Retail Dataset
        ↓
Snowflake Stage
        ↓
Raw Data Table
        ↓
Data Cleaning & Transformation
        ↓
Customer-Level Feature Engineering
        ↓
Random Forest Classification
        ↓
Customer Value Predictions
        ↓
Snowflake Streamlit App


# Retail Customer Value Prediction

<p align="center">
  <a href="https://retail-customer-value-prediction-syzdlhzlpu68vltwm8usf2.streamlit.app/">
    <img src="https://img.shields.io/badge/Live%20Demo-Open%20Application-brightgreen?style=for-the-badge&logo=streamlit" alt="Live Demo"/>
  </a>
</p>

**Live Application:** https://retail-customer-value-prediction-syzdlhzlpu68vltwm8usf2.streamlit.app/

An end-to-end Machine Learning project built using Python, Streamlit, Random Forest, and the Online Retail Dataset.

The project classifies customers into **Regular Value** and **High Value** customers using a Random Forest Classifier.
