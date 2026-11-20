import joblib
import pandas as pd
import streamlit as st
import sqlite3
from datetime import datetime

st.set_page_config(page_title="Churn Risk Checker", layout="wide")

saved = joblib.load("churn_model.joblib")
model = saved["model"]
columns = saved["columns"]
conn = sqlite3.connect("loan_portal.db")
conn.execute("""CREATE TABLE IF NOT EXISTS risk_checks (
id INTEGER PRIMARY KEY,
checked_at TEXT,
age INTEGER,
tenure_months INTEGER,
monthly_premium REAL,
complaints INTEGER,
product TEXT,
risk REAL
)""")
conn.commit()
conn.close()

st.title("Customer Churn Risk Checker")
st.caption("Practice data only. Built for learning, not for real customer decisions.")
threshold = st.sidebar.slider("High-risk threshold", 0.1, 0.9, 0.3, 0.05)
st.sidebar.caption("Lower threshold = more customers flagged (higher recall, lower precision).")

age = st.number_input("Age", min_value=18, max_value=100, value=40)
tenure = st.number_input("Tenure (months)", min_value=0, max_value=600, value=24)
premium = st.number_input("Monthly premium", min_value=0, value=300)
complaints = st.number_input("Complaints", min_value=0, max_value=50, value=0)
product = st.selectbox("Product", ["Pension", "Life", "Savings"])

if st.button("Check risk"):
    row = {
        "age": age,
        "tenure_months": tenure,
        "monthly_premium": premium,
        "complaints": complaints,
        "product_Pension": 1 if product == "Pension" else 0,
        "product_Savings": 1 if product == "Savings" else 0,
    }
    X_new = pd.DataFrame([row])[columns]
    risk = model.predict_proba(X_new)[0, 1]
    conn = sqlite3.connect("loan_portal.db")
    conn.execute(
        "INSERT INTO risk_checks (checked_at, age, tenure_months, monthly_premium, complaints, product, risk) VALUES (?, ?, ?, ?, ?, ?, ?)",
        (datetime.now().strftime("%Y-%m-%d %H:%M"), age, tenure, premium, complaints, product, float(risk)),
    )
    conn.commit()
    conn.close()
    st.metric("Churn risk", f"{risk:.0%}")
    if risk >= threshold:
        st.error("High risk: follow up with this customer")
    else:
        st.success("Lower risk")
    
    options = list(range(complaints, complaints + 6))
    what_if = pd.DataFrame([{**row, "complaints": c} for c in options])[columns]
    st.caption("How this customer's risk would change with more complaints")
    st.line_chart(pd.Series(model.predict_proba(what_if)[:, 1], index=options))
st.subheader("Recent checks")
conn = sqlite3.connect("loan_portal.db")
history = pd.read_sql("SELECT * FROM risk_checks ORDER BY id DESC LIMIT 10", conn)
conn.close()
st.dataframe(history, hide_index=True)

st.subheader("Top 20 at-risk customers (practice data)")

conn = sqlite3.connect("loan_portal.db")
customers = pd.read_sql("SELECT rowid AS customer_id, * FROM customers_big", conn)
conn.close()

data = pd.get_dummies(customers, columns=["product"], drop_first=True)
customers["risk"] = model.predict_proba(data[columns])[:, 1]

top = customers.sort_values("risk", ascending=False).head(20)
top = top.drop(columns=["churned"])
top["risk"] = top["risk"].round(3)

flagged = int((customers["risk"] >= threshold).sum())
st.write(f"{flagged} of {len(customers)} customers are at or above the {threshold:.2f} risk threshold")
st.dataframe(top, hide_index=True)
