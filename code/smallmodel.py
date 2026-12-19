
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


# --------------------------------------------------
# 1. SETTINGS
# --------------------------------------------------

MODEL_NAME = "AnkitAI/distilbert-base-uncased-financial-news-sentiment-analysis"

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_DIR / "traintestval" / "train_qwen_labeled.csv"
SAVE_PATH = PROJECT_DIR / "finsense_finetuned"

BATCH_SIZE = 8
EPOCHS = 5
LEARNING_RATE = 1e-5
MAX_LENGTH = 128

best_f1 = -1
epochs_without_improvement = 0

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# --------------------------------------------------
# 2. LOAD AND PREPARE DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

label2id = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

df = df.dropna(
    subset=["Article_title", "qwen_sentiment"]
).copy()

df["qwen_sentiment"] = (
    df["qwen_sentiment"].str.lower().str.strip()
)

df = df[df["qwen_sentiment"].isin(label2id)]

df["label"] = df["qwen_sentiment"].map(label2id)

train_df, val_df = train_test_split(
    df[["Article_title", "label"]],
    test_size=0.20,
    random_state=SEED,
    stratify=df["label"]
)

print("Training examples:", len(train_df))
print("Validation examples:", len(val_df))


# --------------------------------------------------
# 3. LOAD FINSENSE
# --------------------------------------------------

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME
)

model.config.id2label = {
    0: "negative",
    1: "neutral",
    2: "positive"
}

model.config.label2id = label2id

model.to(device)


# --------------------------------------------------
# 4. PYTORCH DATASET
# --------------------------------------------------

class HeadlineDataset(Dataset):

    def __init__(self, dataframe):
        self.texts = dataframe["Article_title"].tolist()
        self.labels = dataframe["label"].tolist()

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        return self.texts[index], self.labels[index]


def collate_batch(batch):

    texts, labels = zip(*batch)

    encoded = tokenizer(
        list(texts),
        padding=True,
        truncation=True,
        max_length=MAX_LENGTH,
        return_tensors="pt"
    )

    encoded["labels"] = torch.tensor(
        labels, dtype=torch.long
    )

    return encoded


train_dataset = HeadlineDataset(train_df)
val_dataset = HeadlineDataset(val_df)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    collate_fn=collate_batch,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    collate_fn=collate_batch,
    num_workers=0
)


# --------------------------------------------------
# 5. OPTIMIZER AND LOSS
# --------------------------------------------------

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE,
    weight_decay=0.05
)

criterion = torch.nn.CrossEntropyLoss()


# --------------------------------------------------
# 6. VALIDATION FUNCTION
# --------------------------------------------------

def evaluate():

    model.eval()

    all_predictions = []
    all_labels = []

    total_loss = 0

    with torch.no_grad():

        for batch in val_loader:

            labels = batch.pop("labels").to(device)

            inputs = {
                key: value.to(device)
                for key, value in batch.items()
            }

            outputs = model(**inputs)

            loss = criterion(outputs.logits, labels)

            predictions = torch.argmax(
                outputs.logits, dim=1
            )

            total_loss += loss.item()

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    accuracy = accuracy_score(
        all_labels, all_predictions
    )

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    return (
        total_loss / len(val_loader),
        accuracy,
        macro_f1
    )


# --------------------------------------------------
# 7. PYTORCH TRAINING LOOP
# --------------------------------------------------

best_f1 = -1

for epoch in range(EPOCHS):

    model.train()

    total_train_loss = 0

    for batch in train_loader:

        optimizer.zero_grad()

        labels = batch.pop("labels").to(device)

        inputs = {
            key: value.to(device)
            for key, value in batch.items()
        }

        outputs = model(**inputs)

        loss = criterion(outputs.logits, labels)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        optimizer.step()

        total_train_loss += loss.item()

    train_loss = total_train_loss / len(train_loader)

    val_loss, val_accuracy, val_f1 = evaluate()

    print(f"\nEpoch {epoch + 1}/{EPOCHS}")
    print(f"Training loss:   {train_loss:.4f}")
    print(f"Validation loss: {val_loss:.4f}")
    print(f"Validation accuracy: {val_accuracy:.4f}")
    print(f"Validation macro-F1: {val_f1:.4f}")

    # Save the best model
    if val_f1 > best_f1:

        best_f1 = val_f1
        epoch_without_improvement = 0

        model.save_pretrained(SAVE_PATH)
        tokenizer.save_pretrained(SAVE_PATH)

        print("Best model saved!")
    else:
        epoch_without_improvement += 1
        print(f"No improvement for {epoch_without_improvement} epochs.")

    if epochs_without_improvement >= 3:
        print("Early stopping triggered.")
        break


# --------------------------------------------------
# 8. FINISHED
# --------------------------------------------------

print("\nFINETUNING COMPLETE")
print("Best validation macro-F1:", round(best_f1, 4))
print("Model saved at:", SAVE_PATH)
