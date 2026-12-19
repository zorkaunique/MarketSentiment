
import pandas as pd
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(r"C:/Users/user/Documents/SDU/MarketSentimentExam/traintestval/test_to_label.csv", encoding="cp1252")

print("Number of headlines:", len(df))
print("\nColumns:")
print(df.columns.tolist())

print("\nFirst five rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nUnique values in each column:")
for column in df.columns:
    print(f"\n{column}:")
    print(df[column].value_counts().head(10))
