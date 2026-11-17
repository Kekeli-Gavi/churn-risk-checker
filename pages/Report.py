import sqlite3
import joblib
import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix,  recall_score, precision_score

st.set_page_config(page_title="Model Report", layout="wide")
st.title("Model Report")
st.caption("Practice data only. Results do not apply to real customers.")

saved = joblib.load("churn_model.joblib")
model = saved["model"]
columns = saved["columns"]

conn = sqlite3.connect("loan_portal.db")
df = pd.read_sql("SELECT * FROM customers_big", conn)
conn.close()

data = pd.get_dummies(df, columns=["product"], drop_first=True)
x = data[columns]
y = data["churned"]
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

proba = model.predict_proba(x_test)[:, 1]
threshold = st.slider("Threshold", 0.1, 0.9, 0.3, 0.05)
pred = (proba >= threshold).astype(int)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Customers", len(df))
c2.metric("Churn rate", f"{y.mean():.1%}")
c3.metric("Recall", f"{recall_score(y_test, pred, zero_division=0):.0%}")
c4.metric("Precision", f"{precision_score(y_test, pred, zero_division=0):.0%}")

st.subheader("confusion matrix (200 unseen customers)")
cm = confusion_matrix(y_test, pred)
st.table(pd.DataFrame(cm, index=["Actually stayed", "Actually left"], columns=["Predicted stay", "Predicted leave"]))

st.subheader("What drives churn (model weights)")
st.bar_chart(pd.Series(model.coef_[0], index=columns))

st.subheader("Churn rate by number of complaints")
st. bar_chart(df.groupby("complaints")["churned"].mean())
