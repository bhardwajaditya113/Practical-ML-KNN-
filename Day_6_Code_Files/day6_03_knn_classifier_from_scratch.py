from collections import Counter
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


def train_test_split(frame, test_size=0.25, random_state=42):
    shuffled = frame.sample(frac=1, random_state=random_state).reset_index(drop=True)
    test_count = int(len(shuffled) * test_size)
    return shuffled.iloc[test_count:].reset_index(drop=True), shuffled.iloc[:test_count].reset_index(drop=True)


def predict_one_knn(train_X, train_y, sample, k=5):
    distances = np.sqrt(((train_X - sample) ** 2).sum(axis=1))
    nearest_indexes = np.argsort(distances)[:k]
    nearest_labels = train_y.iloc[nearest_indexes]
    return Counter(nearest_labels).most_common(1)[0][0]


df = pd.read_csv(DATA_PATH)
train_df, test_df = train_test_split(df)

train_X, test_X = min_max_scale(train_df[FEATURES], test_df[FEATURES])
train_y = train_df["needs_support"]
test_y = test_df["needs_support"]

predictions = [predict_one_knn(train_X, train_y, row, k=5) for _, row in test_X.iterrows()]

result = test_df[["student_id", "needs_support"]].copy()
result["prediction"] = predictions
result["correct"] = result["needs_support"] == result["prediction"]

print("\nDAY 6.3 - KNN CLASSIFIER FROM SCRATCH")
print("=" * 42)
print(result)
print(f"\nAccuracy: {result['correct'].mean():.2f}")
print("\nTakeaway:")
print("KNN predicts a new row by asking: what did the closest training examples do?")
