import pandas as pd
from pathlib import Path

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

df = pd.read_csv(PROJECT_DIR / "data" / "labeled data" / "train_qwen_labeled.csv")

# Basic information
print("\nDATASET OVERVIEW")
print("-------------------------")

print("Number of rows:", len(df))
print("Number of columns:", len(df.columns))

print("\nColumns:")
print(df.columns.tolist())

# Check missing values
print("\nMISSING VALUES")
print("-------------------------")
print(df.isnull().sum())

# Sentiment distribution
print("\nSENTIMENT DISTRIBUTION")
print("-------------------------")

print(df["qwen_sentiment"].value_counts())

print("\nSENTIMENT PERCENTAGES")
print("-------------------------")

print(
    df["qwen_sentiment"]
    .value_counts(normalize=True) * 100
)

# Check invalid labels
valid_labels = [
    "negative",
    "neutral",
    "positive"
]

invalid = df[
    ~df["qwen_sentiment"].isin(valid_labels)
]

print("\nINVALID LABELS:", len(invalid))

# Show examples
print("\nEXAMPLE HEADLINES")
print("-------------------------")

print(
    df[["Article_title", "qwen_sentiment"]]
    .head(10)
)

print("\nINSPECTION COMPLETE!")