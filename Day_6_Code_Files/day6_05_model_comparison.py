from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(__file__).parent / "data" / "day6_student_success.csv"
FEATURES = [
    "hours_studied",
    "practice_quizzes",
    "attendance_pct",
    "previous_score",
    "project_score",
    "ai_tool_usage",
    "submitted_on_time",
]


def min_max_scale(train, test):
    minimum = train.min()
    maximum = train.max()
    return (train - minimum) / (maximum - minimum), (test - minimum) / (maximum - minimum)


def split(frame, random_state=42):
    shuffled = frame.sample(frac=1, random_state=random_state).reset_index(drop=True)
    return shuffled.iloc[7:].reset_index(drop=True), shuffled.iloc[:7].reset_index(drop=True)


def knn_predict(train_X, train_y, test_X, k):
    predictions = []
    for _, sample in test_X.iterrows():
        distances = np.sqrt(((train_X - sample) ** 2).sum(axis=1))
        nearest = np.argsort(distances)[:k]
        predictions.append(train_y.iloc[nearest].mode().iloc[0])
    return np.array(predictions)


def metrics(actual, predicted):
    actual = np.array(actual)
    predicted = np.array(predicted)
    tp = ((actual == 1) & (predicted == 1)).sum()
    tn = ((actual == 0) & (predicted == 0)).sum()
    fp = ((actual == 0) & (predicted == 1)).sum()
    fn = ((actual == 1) & (predicted == 0)).sum()
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return {
        "accuracy": round((tp + tn) / len(actual), 2),
        "precision": round(precision, 2),
        "recall": round(recall, 2),
        "f1": round(f1, 2),
    }


df = pd.read_csv(DATA_PATH)
train_df, test_df = split(df)
train_X, test_X = min_max_scale(train_df[FEATURES], test_df[FEATURES])
actual = test_df["needs_support"]

baseline_prediction = np.repeat(train_df["needs_support"].mode().iloc[0], len(test_df))

rows = [{"model": "baseline_majority", **metrics(actual, baseline_prediction)}]
for k in [1, 3, 5, 7]:
    rows.append({"model": f"knn_k_{k}", **metrics(actual, knn_predict(train_X, train_df["needs_support"], test_X, k))})

comparison = pd.DataFrame(rows).sort_values(["recall", "f1", "accuracy"], ascending=False)

print("\nDAY 6.5 - MODEL COMPARISON")
print("=" * 30)
print(comparison.to_string(index=False))

print("\nDecision tip:")
print("Pick the model using the metric that matches the business problem, not only the highest accuracy.")
