from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(__file__).parent / "data" / "day6_student_success.csv"
FEATURE_COLUMNS = [
    "hours_studied",
    "practice_quizzes",
    "attendance_pct",
    "previous_score",
    "project_score",
    "ai_tool_usage",
    "submitted_on_time",
]
LABEL_COLUMN = "needs_support"


def min_max_scale(frame, columns):
    scaled = frame.copy()
    for column in columns:
        minimum = scaled[column].min()
        maximum = scaled[column].max()
        scaled[column] = (scaled[column] - minimum) / (maximum - minimum)
    return scaled


df = pd.read_csv(DATA_PATH)

print("\nDAY 6.1 - DATA QUALITY + PREPROCESSING")
print("=" * 44)
print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values per column:")
print(df.isna().sum())

print("\nClass balance:")
print(df[LABEL_COLUMN].value_counts().rename({0: "no_support", 1: "needs_support"}))

X = df[FEATURE_COLUMNS]
y = df[LABEL_COLUMN]

scaled_X = min_max_scale(X, FEATURE_COLUMNS)

print("\nOriginal feature sample:")
print(X.head(3))

print("\nScaled feature sample:")
print(np.round(scaled_X.head(3), 3))

print("\nTakeaway:")
print("Preprocessing turns messy real-world columns into model-ready numbers.")
