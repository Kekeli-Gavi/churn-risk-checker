import sqlite3
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

conn = sqlite3.connect("loan_portal.db")
df = pd.read_sql("SELECT * FROM customers_big", conn)
conn.close()

df = pd.get_dummies(df, columns=["product"], drop_first=True)

x = df.drop(columns=["churned"])
y = df["churned"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(x_train, y_train)

pred = model.predict(x_test)
print("Accuracy:", accuracy_score(y_test, pred))
print("Always-stay baseline:", 1 - y_test.mean())

for name, c in zip(x.columns, model.coef_[0]):
    print(name, round(c, 3))

from sklearn.metrics import confusion_matrix, recall_score, precision_score

print(confusion_matrix(y_test, pred))
print("Recall:", recall_score(y_test, pred))
print("Precision:", precision_score(y_test, pred))

proba = model.predict_proba(x_test)[:, 1]
pred_30 = (proba >=0.3).astype(int)

print(confusion_matrix(y_test, pred_30))
print("Recall at 0.3:", recall_score(y_test, pred_30))
print("Precision at 0.3:", precision_score(y_test, pred_30))

for t in [0.5, 0.4, 0.3, 0.2, 0.1]:
    p = (proba >= t).astype(int)
    print(t, "flagged:", p.sum(), "recall:", round(recall_score(y_test, p), 2), "precision:", round(precision_score(y_test, p), 2))
    
import joblib

joblib.dump({"model": model, "columns": list(x.columns)}, "churn_model.joblib")
print("Model saved")