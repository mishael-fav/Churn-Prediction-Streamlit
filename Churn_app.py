import streamlit as st
import pandas as pd
import joblib
import os

MODEL_PATH = "churn_model.pkl"

# Load model
model = joblib.load(MODEL_PATH)

st.title("🔮 Customer Churn Prediction")

# Example single entry
num_orders = st.number_input("Number of Orders", min_value=0, value=5, step=1)
purchase_days = st.number_input("Purchase Days", min_value=0, value=10, step=1)
total_revenue = st.number_input("Total Revenue ($)", min_value=0.0, value=500.0, step=1.0)
total_quantity = st.number_input("Total Quantity", min_value=0, value=50, step=1)
num_line_items = st.number_input("Number of Line Items", min_value=0, value=40, step=1)
lifespan_days = st.number_input("Customer Lifespan (days)", min_value=0, value=365, step=1)

if st.button("Predict"):
    avg_order_value = total_revenue / num_orders if num_orders > 0 else 0
    purchase_frequency = num_orders / purchase_days if purchase_days > 0 else 0
    avg_items_per_order = num_line_items / num_orders if num_orders > 0 else 0

    features = [[num_orders, purchase_days, total_revenue, avg_order_value,
                 total_quantity, num_line_items, lifespan_days,
                 purchase_frequency, avg_items_per_order]]
    
    prob = model.predict_proba(features)[0][1]
    churn_flag = int(prob > 0.5)
    
    st.metric("Churn Probability", f"{prob:.2f}")
    st.success("⚠️ At Risk of Churn" if churn_flag else "✅ Likely to Stay")
