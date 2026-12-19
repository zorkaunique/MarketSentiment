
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

# -----------------------------------------
# 1. PATHS AND SETTINGS
# -----------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = PROJECT_DIR / "traintestval" / "test_to_label.csv"
MODEL_PATH = PROJECT_DIR / "finsense_finetuned"

OUTPUT_PATH = PROJECT_DIR / "traintestval" / "finsense_human_predictions.csv"

BATCH_SIZE = 16
MAX_LENGTH = 128

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Using device:", device)


# -----------------------------------------
# 2. LOAD HUMAN-LABELLED DATA
# -----------------------------------------

df = pd.read_csv(DATA_PATH, encoding="cp1252")

df = df.dropna(subset=["Article_title", "my_label"]).copy()

df["my_label"] = df["my_label"].str.lower().str.strip()

label2id = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

df = df[df["my_label"].isin(label2id)].copy()

true_labels = df["my_label"].map(label2id).tolist()

print("Headlines to evaluate:", len(df))


# -----------------------------------------
# 3. LOAD FINE-TUNED FINSENSE
# -----------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(device)
model.eval()

print("Fine-tuned FinSense loaded!")


# -----------------------------------------
# 4. PREDICT SENTIMENT
# -----------------------------------------
start_time = time.perf_counter()
all_predictions = []

headlines = df["Article_title"].tolist()

with torch.inference_mode():

    for start in range(0, len(headlines), BATCH_SIZE):

        batch_texts = headlines[start:start + BATCH_SIZE]

        inputs = tokenizer(
            batch_texts,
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

        predictions = torch.argmax(
            outputs.logits,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().tolist()
        )

end_time = time.perf_counter()
total_time = end_time - start_time
average_time_per_headline = total_time / len(headlines)

print(f"Total evaluation time: {total_time:.4f} seconds")
print(f"Average time per headline: {average_time_per_headline:.4f} seconds")

# -----------------------------------------
# 5. CALCULATE METRICS
# -----------------------------------------

id2label = {
    0: "negative",
    1: "neutral",
    2: "positive"
}

predicted_labels = [
    id2label[prediction]
    for prediction in all_predictions
]

accuracy = accuracy_score(
    true_labels,
    all_predictions
)

macro_f1 = f1_score(
    true_labels,
    all_predictions,
    average="macro"
)

print("\nFINSENSE HUMAN EVALUATION")
print("-------------------------")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro-F1: {macro_f1:.4f}")

print("\nCLASSIFICATION REPORT")
print("-------------------------")

print(classification_report(
    true_labels,
    all_predictions,
    labels=[0, 1, 2],
    target_names=["negative", "neutral", "positive"],
    zero_division=0
))

print("\nCONFUSION MATRIX")
print("-------------------------")

print(confusion_matrix(
    true_labels,
    all_predictions,
    labels=[0, 1, 2]
))


# -----------------------------------------
# 6. SAVE PREDICTIONS
# -----------------------------------------

df["finsense_prediction"] = predicted_labels

df.to_csv(
    OUTPUT_PATH,
    index=False,
    encoding="utf-8-sig"
)

print("\nPredictions saved to:", OUTPUT_PATH)
print("Evaluation complete!")
