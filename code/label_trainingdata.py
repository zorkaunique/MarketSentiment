
import os
import json
import time
import requests
import pandas as pd

# ==========================================
# 1. CONFIGURATION
# ==========================================

INPUT_FILE = r"C:\\Users\\user\\Documents\\SDU\\MarketSentimentExam\\traintestval\\train.csv"

OUTPUT_FILE = "train_qwen_labeled.csv"

HEADLINE_COLUMN = "Article_title"

LABEL_COLUMN = "qwen_sentiment"

OLLAMA_URL = "http://localhost:11434/api"

# None = automatically detect an installed Qwen model
# If you have multiple Qwen models, enter the exact name from ollama list.
MODEL =  "qwen2.5:7b"

BATCH_SIZE = 20

# Start by labelling only 20 headlines.
# After checking the results, change this to None
# to label the remaining dataset.
MAX_NEW_ROWS = None

# ==========================================
# 2. DETECT QWEN MODEL
# ==========================================

def get_model():

    response = requests.get(
        f"{OLLAMA_URL}/tags",
        timeout=30
    )

    response.raise_for_status()

    models = response.json()["models"]

    available_models = [
        model["name"] for model in models
    ]

    print("\nInstalled Ollama models:")
    for name in available_models:
        print("-", name)

    if MODEL is not None:
        if MODEL not in available_models:
            raise ValueError(
                f"Model {MODEL} was not found."
            )
        return MODEL

    qwen_models = [
        name for name in available_models
        if "qwen" in name.lower()
    ]

    if len(qwen_models) == 1:
        return qwen_models[0]

    if len(qwen_models) == 0:
        raise ValueError(
            "No Qwen model found. Check ollama list."
        )

    raise ValueError(
        "Multiple Qwen models found. "
        "Set MODEL to your preferred model name."
    )


# ==========================================
# 3. SENTIMENT CLASSIFICATION PROMPT
# ==========================================

def create_prompt(headline):

    return f"""
You are an expert financial news sentiment classifier.

Classify the following financial news headline
from the perspective of the company concerned.

Choose exactly one label:

positive
neutral
negative

Definitions:

positive:
News likely to have a favourable impact on the
company's stock price or business outlook.

negative:
News likely to have an unfavourable impact on the
company's stock price or business outlook.

neutral:
News that is factual, ambiguous, or has no clear
positive or negative financial implication.

Important rules:
- Consider the financial implications, not just
  whether the words sound positive or negative.
- Do not invent information that is not in the headline.
- If the sentiment is unclear, choose neutral.
- Return only valid JSON.
- Use lowercase labels.

Required output format:

{{"sentiment": "positive"}}

Headline: {headline}
"""


# ==========================================
# 4. ASK QWEN FOR A SENTIMENT LABEL
# ==========================================

def classify_headline(headline, model):

    prompt = create_prompt(headline)

    for attempt in range(3):

        try:

            response = requests.post(
                f"{OLLAMA_URL}/chat",
                json={
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    "stream": False,
                    "format": "json",
                    "options": {
                        "temperature": 0
                    }
                },
                timeout=300
            )

            response.raise_for_status()

            result = response.json()

            content = result["message"]["content"]

            parsed = json.loads(content)

            label = str(
                parsed["sentiment"]
            ).strip().lower()

            valid_labels = [
                "negative",
                "neutral",
                "positive"
            ]

            if label in valid_labels:
                return label

            raise ValueError(
                f"Invalid label returned: {label}"
            )

        except Exception as error:

            print(
                f"Attempt {attempt + 1} failed: {error}"
            )

            if attempt < 2:
                time.sleep(2)

    # Do not silently assign a random label.
    return "ERROR"


# ==========================================
# 5. COUNT ALREADY LABELLED ROWS
# ==========================================

def count_completed_rows():

    if not os.path.exists(OUTPUT_FILE):
        return 0

    total = 0

    for chunk in pd.read_csv(
        OUTPUT_FILE,
        chunksize=10000
    ):
        total += len(chunk)

    return total


# ==========================================
# 6. MAIN LABELLING PROCESS
# ==========================================

def main():

    model = get_model()

    print("\nUsing model:", model)

    completed = count_completed_rows()

    print("Previously labelled rows:", completed)

    processed_this_run = 0

    for chunk in pd.read_csv(
        INPUT_FILE,
        chunksize=BATCH_SIZE
    ):

        # Skip rows already saved.
        if completed >= len(chunk):
            completed -= len(chunk)
            continue

        chunk = chunk.iloc[completed:].copy()
        completed = 0

        # Stop after the requested number of new rows.
        if MAX_NEW_ROWS is not None:

            remaining = (
                MAX_NEW_ROWS - processed_this_run
            )

            if remaining <= 0:
                break

            chunk = chunk.iloc[:remaining].copy()

        if chunk.empty:
            break

        if HEADLINE_COLUMN not in chunk.columns:
            raise ValueError(
                f"Column '{HEADLINE_COLUMN}' not found. "
                f"Available columns: {list(chunk.columns)}"
            )

        labels = []

        for headline in chunk[HEADLINE_COLUMN]:

            if pd.isna(headline) or not str(headline).strip():

                label = "neutral"

            else:

                label = classify_headline(
                    str(headline),
                    model
                )

            labels.append(label)

            print(
                f"Row {processed_this_run + 1}: {label}"
            )

        chunk[LABEL_COLUMN] = labels

        # Save completed batch.
        chunk.to_csv(
            OUTPUT_FILE,
            mode="a",
            header=not os.path.exists(OUTPUT_FILE),
            index=False
        )

        processed_this_run += len(chunk)

        print(
            f"\nSaved {processed_this_run} new rows."
        )

        print(
            f"Total labelled rows: "
            f"{count_completed_rows()}\n"
        )

        if MAX_NEW_ROWS is not None:
            if processed_this_run >= MAX_NEW_ROWS:
                break

    print("\nLabelling process finished!")
    print("Output file:", OUTPUT_FILE)


# ==========================================
# 7. RUN
# ==========================================

if __name__ == "__main__":
    main()
