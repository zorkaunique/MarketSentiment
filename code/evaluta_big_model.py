
import pandas as pd
import torch
import time

from pathlib import Path
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# 1. Settings
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "traintestval" / "test_to_label.csv"
OUTPUT_PATH = PROJECT_DIR / "traintestval" / "finbert_human_predictions.csv"

MODEL_NAME = "ProsusAI/finbert"

BATCH_SIZE = 16
MAX_LENGTH = 128

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)

# 2. Load human-labelled data
df = pd.read_csv(DATA_PATH, encoding="cp1252")

df = df.dropna(subset=["Article_title", "my_label"]).copy()
df["my_label"] = df["my_label"].str.lower().str.strip()

valid_labels = ["negative", "neutral", "positive"]
df = df[df["my_label"].isin(valid_labels)].copy()

true_labels = df["my_label"].tolist()
headlines = df["Article_title"].tolist()

# 3. Load pretrained FinBERT
print("Loading FinBERT...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

model.to(device)
model.eval()

# IMPORTANT: FinBERT uses a different numerical label order
id2label = {
    int(key): value.lower()
    for key, value in model.config.id2label.items()
}

print("FinBERT labels:", id2label)

# 4. Predict sentiment
predictions = []

start_time = time.perf_counter()

with torch.inference_mode():

    for start in range(0, len(headlines), BATCH_SIZE):

        batch = headlines[start:start + BATCH_SIZE]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(device)
            for key, value in inputs.items()
        }

        outputs = model(**inputs)

        batch_predictions = torch.argmax(
            outputs.logits, dim=1
        ).cpu().tolist()

        predictions.extend(
            id2label[prediction]
            for prediction in batch_predictions
        )

inference_time = time.perf_counter() - start_time

# 5. Evaluate
accuracy = accuracy_score(true_labels, predictions)

macro_f1 = f1_score(
    true_labels,
    predictions,
    labels=valid_labels,
    average="macro"
)

print("\nFINBERT HUMAN EVALUATION")
print("------------------------")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro-F1: {macro_f1:.4f}")
print(f"Inference time: {inference_time:.3f} seconds")
print(f"Average per headline: {inference_time / len(df):.4f} seconds")

print("\nCLASSIFICATION REPORT")

print(classification_report(
    true_labels,
    predictions,
    labels=valid_labels,
    zero_division=0
))

print("\nCONFUSION MATRIX")

print(confusion_matrix(
    true_labels,
    predictions,
    labels=valid_labels
))

# 6. Save predictions
df["finbert_prediction"] = predictions

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\nPredictions saved to:", OUTPUT_PATH)
print("FinBERT evaluation complete!")
