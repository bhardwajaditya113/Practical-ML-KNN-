from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).parent
DATA_PATH = BASE_DIR / "data" / "day6_student_success.csv"
OUTPUT_DIR = BASE_DIR / "visualizations"
FEATURES = [
    "hours_studied",
    "practice_quizzes",
    "attendance_pct",
    "previous_score",
    "project_score",
    "ai_tool_usage",
    "submitted_on_time",
]


def svg_escape(text):
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_svg(path, width, height, elements):
    path.write_text(
        "\n".join(
            [
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                '<rect width="100%" height="100%" fill="#F8FAFC"/>',
                *elements,
                "</svg>",
            ]
        ),
        encoding="utf-8",
    )


def text(x, y, value, size=14, fill="#111827", weight="400", anchor="start"):
    return (
        f'<text x="{x}" y="{y}" font-family="Arial, sans-serif" font-size="{size}" '
        f'fill="{fill}" font-weight="{weight}" text-anchor="{anchor}">{svg_escape(value)}</text>'
    )


def bar_chart(path, title, labels, values, color="#2563EB"):
    width, height = 900, 520
    margin_left, margin_bottom, top = 95, 90, 80
    chart_w, chart_h = 720, 330
    max_value = max(values) if values else 1
    bar_gap = 28
    bar_w = (chart_w - bar_gap * (len(values) - 1)) / len(values)

    elements = [
        text(35, 42, title, size=24, weight="700"),
        f'<line x1="{margin_left}" y1="{top + chart_h}" x2="{margin_left + chart_w}" y2="{top + chart_h}" stroke="#CBD5E1"/>',
        f'<line x1="{margin_left}" y1="{top}" x2="{margin_left}" y2="{top + chart_h}" stroke="#CBD5E1"/>',
    ]

    for i, (label, value) in enumerate(zip(labels, values)):
        x = margin_left + i * (bar_w + bar_gap)
        h = 0 if max_value == 0 else (value / max_value) * chart_h
        y = top + chart_h - h
        elements.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" rx="8" fill="{color}"/>')
        elements.append(text(x + bar_w / 2, top + chart_h + 32, label, size=13, fill="#334155", anchor="middle"))
        elements.append(text(x + bar_w / 2, y - 10, round(value, 2), size=14, fill="#111827", weight="700", anchor="middle"))

    write_svg(path, width, height, elements)


def grouped_feature_chart(df):
    summary = df.groupby("needs_support")[["hours_studied", "attendance_pct", "project_score"]].mean()
    labels = ["hours", "attendance", "project"]
    no_support = summary.loc[0].to_list()
    needs_support = summary.loc[1].to_list()

    width, height = 980, 560
    left, top = 105, 90
    chart_w, chart_h = 760, 330
    max_value = max(no_support + needs_support)
    group_w = chart_w / len(labels)
    bar_w = 80
    elements = [
        text(35, 42, "Average Features by Support Class", size=24, weight="700"),
        text(720, 42, "No support", size=14, fill="#2563EB", weight="700"),
        '<rect x="690" y="29" width="18" height="18" fill="#2563EB" rx="3"/>',
        text(720, 68, "Needs support", size=14, fill="#DC2626", weight="700"),
        '<rect x="690" y="55" width="18" height="18" fill="#DC2626" rx="3"/>',
        f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" stroke="#CBD5E1"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" stroke="#CBD5E1"/>',
    ]

    for i, label in enumerate(labels):
        cx = left + i * group_w + group_w / 2
        for offset, value, color in [(-45, no_support[i], "#2563EB"), (45, needs_support[i], "#DC2626")]:
            h = (value / max_value) * chart_h
            x = cx + offset - bar_w / 2
            y = top + chart_h - h
            elements.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" rx="8" fill="{color}"/>')
            elements.append(text(x + bar_w / 2, y - 8, f"{value:.1f}", size=12, weight="700", anchor="middle"))
        elements.append(text(cx, top + chart_h + 34, label, size=14, fill="#334155", anchor="middle"))

    write_svg(OUTPUT_DIR / "02_average_features_by_class.svg", width, height, elements)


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


def metric_values(actual, predicted):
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
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1": f1, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def confusion_matrix_svg(path, metrics):
    width, height = 760, 560
    cells = [
        ("TN", metrics["tn"], 160, 160, "#DCFCE7"),
        ("FP", metrics["fp"], 390, 160, "#FFEDD5"),
        ("FN", metrics["fn"], 160, 330, "#FEE2E2"),
        ("TP", metrics["tp"], 390, 330, "#DBEAFE"),
    ]
    elements = [
        text(35, 42, "Confusion Matrix: KNN k=3", size=24, weight="700"),
        text(250, 105, "Predicted 0", size=15, weight="700", anchor="middle"),
        text(480, 105, "Predicted 1", size=15, weight="700", anchor="middle"),
        text(85, 245, "Actual 0", size=15, weight="700", anchor="middle"),
        text(85, 415, "Actual 1", size=15, weight="700", anchor="middle"),
    ]
    for label, value, x, y, fill in cells:
        elements.append(f'<rect x="{x}" y="{y}" width="180" height="130" rx="12" fill="{fill}" stroke="#94A3B8"/>')
        elements.append(text(x + 90, y + 50, label, size=22, weight="700", anchor="middle"))
        elements.append(text(x + 90, y + 92, value, size=26, weight="700", anchor="middle"))
    write_svg(path, width, height, elements)


def model_comparison_chart(df):
    train_df, test_df = split(df)
    train_X, test_X = min_max_scale(train_df[FEATURES], test_df[FEATURES])
    actual = test_df["needs_support"]

    rows = []
    for k in [1, 3, 5, 7]:
        predicted = knn_predict(train_X, train_df["needs_support"], test_X, k)
        values = metric_values(actual, predicted)
        rows.append((f"k={k}", values["recall"], values["f1"]))

    width, height = 900, 520
    left, top = 95, 90
    chart_w, chart_h = 700, 320
    group_w = chart_w / len(rows)
    bar_w = 60
    elements = [
        text(35, 42, "Model Comparison: Recall and F1", size=24, weight="700"),
        '<rect x="665" y="30" width="18" height="18" fill="#0F766E" rx="3"/>',
        text(692, 44, "Recall", size=14, fill="#0F766E", weight="700"),
        '<rect x="665" y="56" width="18" height="18" fill="#7C3AED" rx="3"/>',
        text(692, 70, "F1", size=14, fill="#7C3AED", weight="700"),
        f'<line x1="{left}" y1="{top + chart_h}" x2="{left + chart_w}" y2="{top + chart_h}" stroke="#CBD5E1"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + chart_h}" stroke="#CBD5E1"/>',
    ]
    for i, (label, recall, f1) in enumerate(rows):
        cx = left + i * group_w + group_w / 2
        for offset, value, color in [(-35, recall, "#0F766E"), (35, f1, "#7C3AED")]:
            h = value * chart_h
            x = cx + offset - bar_w / 2
            y = top + chart_h - h
            elements.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w}" height="{h:.1f}" rx="8" fill="{color}"/>')
            elements.append(text(x + bar_w / 2, y - 8, f"{value:.2f}", size=12, weight="700", anchor="middle"))
        elements.append(text(cx, top + chart_h + 34, label, size=14, fill="#334155", anchor="middle"))

    write_svg(OUTPUT_DIR / "04_model_comparison.svg", width, height, elements)


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    class_counts = df["needs_support"].value_counts().sort_index()
    bar_chart(
        OUTPUT_DIR / "01_class_balance.svg",
        "Class Balance",
        ["No support", "Needs support"],
        [int(class_counts.get(0, 0)), int(class_counts.get(1, 0))],
        color="#2563EB",
    )
    grouped_feature_chart(df)

    train_df, test_df = split(df)
    train_X, test_X = min_max_scale(train_df[FEATURES], test_df[FEATURES])
    predicted = knn_predict(train_X, train_df["needs_support"], test_X, k=3)
    values = metric_values(test_df["needs_support"], predicted)
    confusion_matrix_svg(OUTPUT_DIR / "03_confusion_matrix.svg", values)
    model_comparison_chart(df)

    print("\nDAY 6.7 - VISUALIZATIONS")
    print("=" * 29)
    print("Created SVG charts:")
    for svg in sorted(OUTPUT_DIR.glob("*.svg")):
        print(f"- {svg}")
    print("\nOpen these SVG files in a browser, VS Code preview, or insert them into slides.")


if __name__ == "__main__":
    main()
