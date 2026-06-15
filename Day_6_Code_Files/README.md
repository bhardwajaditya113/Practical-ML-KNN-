# Day 6 Code Files: Practical ML Model Building + GenAI Bridge

Day 6 turns the Day 5 workflow into a more realistic model-building session.
The code uses only standard Python plus NumPy and Pandas so it can run in the
current training lab without installing scikit-learn.

## Topic Flow

1. `day6_01_data_quality_preprocessing.py` - inspect data, separate features/label, and normalize columns.
2. `day6_02_scaling_and_distance.py` - see why distance-based models need scaling.
3. `day6_03_knn_classifier_from_scratch.py` - build a KNN classifier step by step.
4. `day6_04_confusion_matrix_metrics.py` - calculate accuracy, precision, recall, F1, and confusion matrix.
5. `day6_05_model_comparison.py` - compare KNN with a simple rule baseline.
6. `day6_06_answered_mini_project.py` - complete support-risk prediction and create GenAI intervention prompts.
7. `day6_07_visualizations.py` - generate SVG charts for class balance, feature patterns, confusion matrix, and model comparison.

## How to Run

From this folder:

```bash
python3 day6_01_data_quality_preprocessing.py
python3 day6_02_scaling_and_distance.py
python3 day6_03_knn_classifier_from_scratch.py
python3 day6_04_confusion_matrix_metrics.py
python3 day6_05_model_comparison.py
python3 day6_06_answered_mini_project.py
python3 day6_07_visualizations.py
```

The visualization script writes charts to `visualizations/`. These are SVG files,
so they can be opened in a browser or inserted into slides.

## Learning Goal

By the end of Day 6, students should be able to explain this workflow:

`raw data -> clean features -> scale -> train classifier -> evaluate -> compare -> use predictions responsibly`

The GenAI bridge shows how an ML prediction can become a safe, useful prompt:
the model flags risk; the LLM helps draft supportive human-readable guidance.
