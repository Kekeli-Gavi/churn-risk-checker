import sqlite3
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 1000

df = pd.DataFrame({"age":rng.integers(21, 70, n), 
    "tenure_months": rng.integers(1, 180, n), 
    "product": rng.choice(["Pension", "Life", "Savings"], n),
    "monthly_premium": rng.integers(100, 800, n),
    "complaints": rng.poisson(1, n),})

score = -1.0 + 0.8 * df["complaints"] - 0.015 * df["tenure_months"]
prob = 1 / (1 + np.exp(-score))
df["churned"] = (rng.random(n) < prob).astype(int)

conn = sqlite3.connect("loan_portal.db")
df.to_sql("customers_big", conn, if_exists="replace", index=False)
conn.close() 

print(df.head())
print(df.shape)
print(df["churned"].mean())
print(df.groupby("churned")[["complaints", "tenure_months"]].mean())
print(df["churned"].sum())