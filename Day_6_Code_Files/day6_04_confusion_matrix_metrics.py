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


def knn_predict(train_X, train_y, test_X, k=5):
    predictions = []
    for _, sample in test_X.iterrows():
        distances = np.sqrt(((train_X - sample) ** 2).sum(axis=1))
        nearest = np.argsort(distances)[:k]
        predictions.append(train_y.iloc[nearest].mode().iloc[0])
    return np.array(predictions)


def classification_report(actual, predicted):
    actual = np.array(actual)
    predicted = np.array(predicted)
    tp = int(((actual == 1) & (predicted == 1)).sum())
    tn = int(((actual == 0) & (predicted == 0)).sum())
    fp = int(((actual == 0) & (predicted == 1)).sum())
    fn = int(((actual == 1) & (predicted == 0)).sum())

    accuracy = (tp + tn) / len(actual)
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return tp, tn, fp, fn, accuracy, precision, recall, f1


df = pd.read_csv(DATA_PATH)
train_df, test_df = split(df)
train_X, test_X = min_max_scale(train_df[FEATURES], test_df[FEATURES])
predicted = knn_predict(train_X, train_df["needs_support"], test_X)
actual = test_df["needs_support"].to_numpy()

tp, tn, fp, fn, accuracy, precision, recall, f1 = classification_report(actual, predicted)

print("\nDAY 6.4 - CONFUSION MATRIX + METRICS")
print("=" * 42)
print("\nConfusion matrix:")
print(pd.DataFrame([[tn, fp], [fn, tp]], index=["Actual 0", "Actual 1"], columns=["Pred 0", "Pred 1"]))

print("\nMetrics:")
print(f"Accuracy : {accuracy:.2f}")
print(f"Precision: {precision:.2f}")
print(f"Recall   : {recall:.2f}")
print(f"F1-score : {f1:.2f}")

print("\nTakeaway:")
print("For student support, recall helps us see whether we missed learners who needed help.")
