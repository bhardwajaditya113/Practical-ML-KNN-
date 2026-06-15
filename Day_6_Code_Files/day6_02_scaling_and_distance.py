from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path(__file__).parent / "data" / "day6_student_success.csv"
FEATURES = ["hours_studied", "practice_quizzes", "attendance_pct", "previous_score"]


def min_max_scale(frame):
    return (frame - frame.min()) / (frame.max() - frame.min())


def euclidean_distance(row_a, row_b):
    return np.sqrt(np.sum((row_a - row_b) ** 2))


df = pd.read_csv(DATA_PATH)
raw = df[FEATURES]
scaled = min_max_scale(raw)

student_a = raw.iloc[0]
student_b = raw.iloc[7]

raw_distance = euclidean_distance(student_a, student_b)
scaled_distance = euclidean_distance(scaled.iloc[0], scaled.iloc[7])

print("\nDAY 6.2 - WHY SCALING MATTERS")
print("=" * 36)
print("\nComparing two students:")
print(pd.DataFrame([student_a, student_b], index=["S001", "S008"]))

print(f"\nRaw distance:    {raw_distance:.2f}")
print(f"Scaled distance: {scaled_distance:.2f}")

print("\nColumn ranges:")
print(raw.max() - raw.min())

print("\nTakeaway:")
print("Distance models can be biased toward large-scale columns unless we scale first.")
