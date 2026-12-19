
import pandas as pd
import requests
import json
import time

from pathlib import Path
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# -----------------------------------------
# 1. SETTINGS
# -----------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "traintestval" / "test_to_label.csv"
OUTPUT_PATH = PROJECT_DIR / "traintestval" / "qwen_human_predictions.csv"

MODEL_NAME = "qwen2.5:7b"
OLLAMA_URL = "http://localhost:11434/api/chat"

LABELS = ["negative", "neutral", "positive"]


# -----------------------------------------
# 2. LOAD HUMAN-LABELLED DATA
# -----------------------------------------

df = pd.read_csv(DATA_PATH, encoding="cp1252")

df = df.dropna(subset=["Article_title", "my_label"]).copy()

df["my_label"] = df["my_label"].str.lower().str.strip()

df = df[df["my_label"].isin(LABELS)].copy()

headlines = df["Article_title"].tolist()
true_labels = df["my_label"].tolist()

print("Headlines to evaluate:", len(headlines))


# -----------------------------------------
# 3. DEFINE SENTIMENT CLASSIFICATION
# -----------------------------------------

def classify_headline(headline):

    prompt = f"""
Classify the financial sentiment of this news headline.

Choose exactly one category:

negative
neutral
positive

Consider the overall financial implication of the headline.

Do not assume that positive company news automatically means
a positive stock-price reaction. Classify the sentiment expressed
by the headline itself.

Headline: {headline}

Return only valid JSON in this format:
{{"sentiment": "negative"}}
"""

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0
            }
        },
        timeout=180
    )

    response.raise_for_status()

    result = response.json()
    content = result["message"]["content"]

    prediction = json.loads(content)["sentiment"]
    prediction = prediction.lower().strip()

    if prediction not in LABELS:
        raise ValueError(f"Invalid prediction: {prediction}")

    return prediction


# -----------------------------------------
# 4. LOAD PREVIOUS PREDICTIONS
# -----------------------------------------

if OUTPUT_PATH.exists():

    previous_df = pd.read_csv(
        OUTPUT_PATH,
        encoding="utf-8-sig"
    )

    if len(previous_df) != len(df):
        raise ValueError(
            "Previous file has a different number of rows. "
            "Stopping to protect existing results."
        )

    if not previous_df["Article_title"].equals(df["Article_title"]):
        raise ValueError(
            "Headlines do not match. "
            "Stopping to protect existing results."
        )

    predictions = (
        previous_df["qwen_prediction"]
        .fillna("ERROR")
        .astype(str)
        .str.lower()
        .str.strip()
        .tolist()
    )

    print("Previous predictions loaded.")

else:

    predictions = ["ERROR"] * len(df)

    print("No previous predictions found.")


# -----------------------------------------
# 5. RETRY ONLY FAILED PREDICTIONS
# -----------------------------------------

failed_indices = [
    i for i, prediction in enumerate(predictions)
    if prediction not in LABELS
]

print("Headlines needing retry:", len(failed_indices))

start_time = time.perf_counter()

for i in failed_indices:

    headline = headlines[i]

    for attempt in range(1, 4):

        try:

            prediction = classify_headline(headline)

            predictions[i] = prediction

            print(
                f"Headline {i+1}: {prediction}",
                flush=True
            )

            break

        except Exception as error:

            print(
                f"Attempt {attempt} failed for headline {i+1}: {error}",
                flush=True
            )

            time.sleep(2)

    else:

        print(
            f"Headline {i+1} still failed after 3 attempts."
        )

total_time = time.perf_counter() - start_time


# -----------------------------------------
# 6. EVALUATE
# -----------------------------------------

valid_indices = [
    i for i, prediction in enumerate(predictions)
    if prediction in LABELS
]

valid_true = [true_labels[i] for i in valid_indices]

valid_predictions = [
    predictions[i] for i in valid_indices
]

if not valid_indices:
    raise RuntimeError("No valid predictions were generated.")

accuracy = accuracy_score(
    valid_true,
    valid_predictions
)

macro_f1 = f1_score(
    valid_true,
    valid_predictions,
    labels=LABELS,
    average="macro",
    zero_division=0
)

print("\nQWEN HUMAN EVALUATION")
print("---------------------")

print(
    f"Successful predictions: "
    f"{len(valid_indices)}/{len(headlines)}"
)

print(f"Accuracy: {accuracy:.4f}")
print(f"Macro-F1: {macro_f1:.4f}")

print(f"Retry inference time: {total_time:.2f} seconds")

print("\nCLASSIFICATION REPORT")

print(classification_report(
    valid_true,
    valid_predictions,
    labels=LABELS,
    zero_division=0
))

print("\nCONFUSION MATRIX")

print(confusion_matrix(
    valid_true,
    valid_predictions,
    labels=LABELS
))


# -----------------------------------------
# 7. SAVE UPDATED PREDICTIONS
# -----------------------------------------

df["qwen_prediction"] = predictions

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\nPredictions saved to:", OUTPUT_PATH)

print(
    "Remaining errors:",
    sum(p not in LABELS for p in predictions)
)

print("Qwen evaluation complete!")
