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


def knn_predict(train_X, train_y, test_X, k=3):
    predictions = []
    for _, sample in test_X.iterrows():
        distances = np.sqrt(((train_X - sample) ** 2).sum(axis=1))
        nearest = np.argsort(distances)[:k]
        predictions.append(train_y.iloc[nearest].mode().iloc[0])
    return np.array(predictions)


def support_prompt(row):
    return (
        "Write a supportive 4-line mentor message for a learner. "
        f"Context: attendance {row.attendance_pct}%, "
        f"{row.practice_quizzes} practice quizzes, previous score {row.previous_score}, "
        f"project score {row.project_score}, submitted on time = {bool(row.submitted_on_time)}. "
        "Tone: encouraging, specific, no shame, include one next action."
    )


df = pd.read_csv(DATA_PATH)
train_df, test_df = split(df)
train_X, test_X = min_max_scale(train_df[FEATURES], test_df[FEATURES])
test_df = test_df.copy()
test_df["predicted_needs_support"] = knn_predict(train_X, train_df["needs_support"], test_X, k=3)

print("\nDAY 6.6 - ANSWERED MINI PROJECT")
print("=" * 36)
print("\nPredictions:")
print(test_df[["student_id", "needs_support", "predicted_needs_support"]].to_string(index=False))

flagged = test_df[test_df["predicted_needs_support"] == 1]

print("\nGenAI-ready prompts for flagged students:")
if flagged.empty:
    print("No learners flagged in this split.")
else:
    for row in flagged.itertuples(index=False):
        print(f"\n{row.student_id}")
        print(support_prompt(row))

print("\nHuman-in-the-loop reminder:")
print("Predictions should guide support, not label or punish students.")
