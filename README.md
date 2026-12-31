# Customer Churn Intelligence Platform

An end-to-end Machine Learning project that predicts customer churn and provides actionable retention strategies using XGBoost and Streamlit.

## Project Overview

This project analyzes telecom customer data to identify customers who are likely to leave the service. It uses Machine Learning models to predict churn probability and categorize customers based on risk levels.

## Key Features

- Data Cleaning and Exploratory Data Analysis
- Logistic Regression and XGBoost Model Comparison
- Hyperparameter Tuning
- Churn Probability Prediction
- SHAP Explainability
- Customer Risk Segmentation
- Retention Strategy Recommendations
- Streamlit Interactive Dashboard
- Single Customer Prediction
- Batch Customer Prediction

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Matplotlib
- Streamlit

## Model Performance

| Model | Accuracy | ROC-AUC |
|---|---:|---:|
| Logistic Regression | 80.55% | 0.8421 |
| XGBoost | 80.48% | 0.8442 |

## Retention Insights

Customers are categorized into three risk groups:

- Low Risk: Loyalty Rewards and Regular Engagement
- Medium Risk: Feedback Calls and Service Improvement
- High Risk: Personalized Discounts and Dedicated Support

## Project Structure

- app.py
- churn_model.pkl
- churn_threshold.pkl
- feature_columns.pkl
- retention_customer_insights.csv
- retention_strategy_summary.csv

## Author

Giridharan Suresh
