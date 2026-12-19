from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

PREDICTIONS_FILE = (
    PROJECT_DIR / "data" / "labeled data" / "combined_predictions.csv"
)

HISTORY_DIR = PROJECT_DIR / "full_history"

OUTPUT_DIR = PROJECT_DIR / "data" / "financial_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

NEUTRAL_THRESHOLD = 0.1

MODELS = {
    "FinSense": "finsense_prediction",
    "FinBERT": "finbert_prediction",
    "Qwen": "qwen_prediction",
}

LABELS = ["negative", "neutral", "positive"]


# ============================================================
# 2. CHECK FILES
# ============================================================

if not PREDICTIONS_FILE.exists():
    alternatives = [
        PROJECT_DIR / "data" / "labeled data" / "combined predictions.csv",
        PROJECT_DIR / "data" / "labeled data" / "combined_predictions.csv",
    ]

    found = next((p for p in alternatives if p.exists()), None)

    if found is None:
        raise FileNotFoundError(
            f"Could not find predictions file:\n{PREDICTIONS_FILE}\n"
            "Check the filename in data/labeled data."
        )

    PREDICTIONS_FILE = found

if not HISTORY_DIR.exists():
    raise FileNotFoundError(
        f"Could not find historical price folder:\n{HISTORY_DIR}"
    )

print("Project folder:", PROJECT_DIR)
print("Predictions file:", PREDICTIONS_FILE)
print("Historical prices:", HISTORY_DIR)


# ============================================================
# 3. LOAD PREDICTIONS
# ============================================================

df = pd.read_csv(PREDICTIONS_FILE)

required_columns = [
    "Date",
    "Stock_symbol",
    *MODELS.values(),
]

missing_columns = [
    col for col in required_columns if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in predictions file: {missing_columns}"
    )

df.insert(0, "headline_row_id", range(1, len(df) + 1))

df["Date"] = (
    pd.to_datetime(df["Date"], errors="coerce", utc=True)
    .dt.tz_localize(None)
    .dt.normalize()
)

df["Stock_symbol"] = (
    df["Stock_symbol"].astype("string").str.strip().str.upper()
)

for col in MODELS.values():
    df[col] = (
        df[col].astype("string").str.strip().str.lower()
    )

print(f"\nLoaded {len(df)} headlines.")


# ============================================================
# 4. LOAD HISTORICAL STOCK PRICES
# ============================================================

price_data = {}

price_files = sorted(HISTORY_DIR.rglob("*.csv"))

if not price_files:
    raise FileNotFoundError(
        f"No CSV files found in {HISTORY_DIR}"
    )

for file in price_files:

    ticker = file.stem.upper()

    try:
        prices = pd.read_csv(file)

        prices.columns = (
            prices.columns.str.strip().str.lower()
        )

        if "date" not in prices.columns:
            continue

        if "adj close" in prices.columns:
            price_column = "adj close"
        elif "adj_close" in prices.columns:
            price_column = "adj_close"
        elif "close" in prices.columns:
            price_column = "close"
        else:
            continue

        prices["date"] = (
            pd.to_datetime(
                prices["date"],
                errors="coerce",
                utc=True
            )
            .dt.tz_localize(None)
            .dt.normalize()
        )

        prices[price_column] = pd.to_numeric(
            prices[price_column],
            errors="coerce"
        )

        prices = prices.dropna(
            subset=["date", price_column]
        )

        prices = (
            prices.sort_values("date")
            .drop_duplicates("date", keep="last")
            .set_index("date")
        )

        price_data[ticker] = prices[price_column]

    except Exception as error:
        print(f"Warning: Could not read {file}: {error}")


print(
    f"Loaded historical prices for {len(price_data)} tickers "
    f"from {len(price_files)} files."
)


# ============================================================
# 5. CALCULATE NEXT-TRADING-DAY RETURNS
# ============================================================

def calculate_return(row):

    ticker = row["Stock_symbol"]
    headline_date = row["Date"]

    if pd.isna(headline_date):
        return pd.Series([
            pd.NaT, pd.NaT, np.nan, "Invalid headline date"
        ])

    if pd.isna(ticker) or ticker not in price_data:
        return pd.Series([
            pd.NaT, pd.NaT, np.nan, "Ticker history unavailable"
        ])

    prices = price_data[ticker]

    future_prices = prices.loc[
        prices.index >= headline_date
    ]

    if len(future_prices) < 2:
        return pd.Series([
            pd.NaT, pd.NaT, np.nan,
            "Fewer than two available trading prices"
        ])

    start_date = future_prices.index[0]
    end_date = future_prices.index[1]

    start_price = float(future_prices.iloc[0])
    end_price = float(future_prices.iloc[1])

    if start_price == 0:
        return pd.Series([
            start_date, end_date, np.nan,
            "Starting price is zero"
        ])

    return_pct = (
        (end_price / start_price) - 1
    ) * 100

    return pd.Series([
        start_date,
        end_date,
        return_pct,
        "Success"
    ])


df[
    [
        "return_start_date",
        "return_end_date",
        "nextday_return_pct",
        "return_status"
    ]
] = df.apply(calculate_return, axis=1)


# ============================================================
# 6. CLASSIFY ACTUAL MARKET DIRECTION
# ============================================================

df["actual_market_direction"] = pd.Series(
    pd.NA,
    index=df.index,
    dtype="string"
)

successful_returns = df["return_status"].eq("Success")

df.loc[
    successful_returns
    & (df["nextday_return_pct"] > NEUTRAL_THRESHOLD),
    "actual_market_direction"
] = "positive"

df.loc[
    successful_returns
    & (df["nextday_return_pct"] < -NEUTRAL_THRESHOLD),
    "actual_market_direction"
] = "negative"

df.loc[
    successful_returns
    & df["nextday_return_pct"].between(
        -NEUTRAL_THRESHOLD,
        NEUTRAL_THRESHOLD,
        inclusive="both"
    ),
    "actual_market_direction"
] = "neutral"


# ============================================================
# 7. CREATE COMMON EVALUATION DATASET
# ============================================================

# Only use observations with:
# 1. A successfully calculated stock return.
# 2. A valid prediction from all three models.

valid_returns = df["return_status"].eq("Success")

valid_predictions = df[
    list(MODELS.values())
].isin(LABELS).all(axis=1)

evaluation_mask = valid_returns & valid_predictions

evaluation_df = df.loc[evaluation_mask].copy()

if evaluation_df.empty:
    raise ValueError(
        "No observations have both valid returns and valid "
        "predictions from all three models."
    )

actual = evaluation_df["actual_market_direction"]

if actual.isna().any():
    raise ValueError(
        "Some evaluated observations have no actual market direction."
    )

print("\nEvaluation observations:", len(evaluation_df))
print(
    "Excluded observations:",
    len(df) - len(evaluation_df)
)


# ============================================================
# 8. COMPARE MODEL PREDICTIONS WITH ACTUAL DIRECTION
# ============================================================

summary_rows = []
confusion_rows = []

for model, prediction_column in MODELS.items():

    predicted = evaluation_df[prediction_column]

    correct = predicted.eq(actual).fillna(False)

    total = len(evaluation_df)
    correct_count = int(correct.sum())
    incorrect_count = total - correct_count

    accuracy = correct_count / total * 100

    class_f1_scores = []

    for label in LABELS:

        true_positive = int(
            ((predicted == label) & (actual == label)).sum()
        )

        false_positive = int(
            ((predicted == label) & (actual != label)).sum()
        )

        false_negative = int(
            ((predicted != label) & (actual == label)).sum()
        )

        precision = (
            true_positive / (true_positive + false_positive)
            if (true_positive + false_positive) > 0
            else 0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if (true_positive + false_negative) > 0
            else 0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0
        )

        class_f1_scores.append(f1)

        confusion_rows.append({
            "Model": model,
            "Actual_direction": label,
            **{
                f"Predicted_{predicted_label}": int(
                    (
                        (actual == label)
                        & (predicted == predicted_label)
                    ).sum()
                )
                for predicted_label in LABELS
            }
        })

    macro_f1 = np.mean(class_f1_scores)

    summary_rows.append({
        "Model": model,
        "Observations": total,
        "Correct_predictions": correct_count,
        "Incorrect_predictions": incorrect_count,
        "Directional_accuracy_pct": round(accuracy, 2),
        "Macro_F1": round(macro_f1, 4)
    })


summary = pd.DataFrame(summary_rows)

summary = summary.sort_values(
    "Directional_accuracy_pct",
    ascending=False
)

confusion = pd.DataFrame(confusion_rows)


# ============================================================
# 9. ACTUAL MARKET-DIRECTION DISTRIBUTION
# ============================================================

direction_counts = (
    actual.value_counts()
    .reindex(LABELS, fill_value=0)
)

direction_distribution = pd.DataFrame({
    "Actual_market_direction": LABELS,
    "Observations": [
        int(direction_counts[label]) for label in LABELS
    ],
    "Percentage": [
        round(
            direction_counts[label] / len(evaluation_df) * 100,
            2
        )
        for label in LABELS
    ]
})


# ============================================================
# 10. MAJORITY-CLASS BASELINE
# ============================================================

majority_direction = direction_counts.idxmax()

baseline_correct = int(direction_counts.max())

baseline_accuracy = (
    baseline_correct / len(evaluation_df) * 100
)

baseline = pd.DataFrame([{
    "Baseline": "Always predict majority class",
    "Predicted_direction": majority_direction,
    "Observations": len(evaluation_df),
    "Correct_predictions": baseline_correct,
    "Incorrect_predictions": (
        len(evaluation_df) - baseline_correct
    ),
    "Accuracy_pct": round(baseline_accuracy, 2)
}])


# ============================================================
# 11. INDIVIDUAL HEADLINE RESULTS
# ============================================================

detail_columns = [
    "headline_row_id",
    "Date",
    "Article_title",
    "Stock_symbol",
    "Publisher",
    "my_label",
    "return_start_date",
    "return_end_date",
    "nextday_return_pct",
    "return_status",
    "actual_market_direction",
    *MODELS.values()
]

details = df[
    [col for col in detail_columns if col in df.columns]
].copy()

for model, prediction_column in MODELS.items():

    has_actual = details["return_status"].eq("Success")

    matches_actual = (
        details[prediction_column]
        .eq(details["actual_market_direction"])
        .fillna(False)
    )

    details[f"{model}_result"] = np.select(
        [
            has_actual & matches_actual,
            has_actual & ~matches_actual
        ],
        [
            "Correct",
            "Incorrect"
        ],
        default="Not evaluated"
    )


# ============================================================
# 12. SAVE OUTPUTS SAFELY
# ============================================================

def save_csv_safely(dataframe, filename):

    output_path = OUTPUT_DIR / filename

    try:
        dataframe.to_csv(output_path, index=False)
        print(f"Saved: {output_path}")

    except PermissionError:

        # If the original file is open in Excel, save a new
        # timestamped version instead of stopping the analysis.

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

        alternative_path = (
            OUTPUT_DIR
            / f"{output_path.stem}_{timestamp}{output_path.suffix}"
        )

        dataframe.to_csv(alternative_path, index=False)

        print(
            "\nWARNING: Could not overwrite "
            f"{output_path.name}."
        )

        print(
            "Saved the results under a new filename instead:"
        )

        print(alternative_path)


save_csv_safely(
    details,
    "market_direction_detailed_results.csv"
)

save_csv_safely(
    summary,
    "market_direction_model_comparison.csv"
)

save_csv_safely(
    direction_distribution,
    "actual_market_direction_distribution.csv"
)

save_csv_safely(
    baseline,
    "majority_class_baseline.csv"
)

save_csv_safely(
    confusion,
    "market_direction_confusion_matrices.csv"
)


# ============================================================
# 13. PRINT RESULTS
# ============================================================

print("\n")
print("=" * 60)
print("MARKET DIRECTION ANALYSIS")
print("=" * 60)

print("\nDATA COVERAGE")

print("Total headlines:", len(df))
print(
    "Successful stock returns:",
    int(successful_returns.sum())
)
print(
    "Observations used for model comparison:",
    len(evaluation_df)
)
print(
    "Excluded observations:",
    len(df) - len(evaluation_df)
)

print("\nRETURN STATUS")

print(
    df["return_status"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nACTUAL MARKET-DIRECTION DISTRIBUTION")

print(
    direction_distribution.to_string(index=False)
)

print("\nMAJORITY-CLASS BASELINE")

print(
    baseline.to_string(index=False)
)

print("\nMODEL COMPARISON")

print(
    summary.to_string(index=False)
)

print("\nCONFUSION MATRICES")

print(
    confusion.to_string(index=False)
)

print("\n")
print("=" * 60)
print("ANALYSIS COMPLETE")
print("=" * 60)

print("\nOutput folder:")
print(OUTPUT_DIR)