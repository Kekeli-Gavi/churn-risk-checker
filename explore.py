import sqlite3
import pandas as pd

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

conn = sqlite3.connect("loan_portal.db")
df = pd.read_sql("select * from customers", conn)
conn.close()

print(df.head())
print(df.shape)
print(df.info())
print(df.describe())
print(df["product"].value_counts())
print(df[df["complaints"] >=3])
print(df[df["tenure_months"] < 12])