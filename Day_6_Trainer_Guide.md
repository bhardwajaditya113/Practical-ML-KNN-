# Day 6 Trainer Guide: Practical ML Model Building + GenAI Bridge

## Session Objective

Help learners move from Day 5 ML basics into a practical classification workflow:

`raw data -> preprocessing -> scaling -> KNN classifier -> evaluation -> model choice -> GenAI support prompt`

## Recommended Flow

1. Open `Day_6_Practical_ML_Model_Building_and_GenAI_Bridge.pptx`.
2. Run the scripts from `Day_6_Code_Files` in order.
3. Pause after each script and ask learners to explain the output in plain English.
4. End with the mini-project and a discussion on human review.

## Live Coding Commands

```bash
cd Day_6_Code_Files
python3 day6_01_data_quality_preprocessing.py
python3 day6_02_scaling_and_distance.py
python3 day6_03_knn_classifier_from_scratch.py
python3 day6_04_confusion_matrix_metrics.py
python3 day6_05_model_comparison.py
python3 day6_06_answered_mini_project.py
python3 day6_07_visualizations.py
```

## Teaching Emphasis

- Scaling is not optional for distance-based models.
- Accuracy alone is not enough.
- Recall matters when missing a support case is costly.
- A baseline keeps model claims honest.
- GenAI should draft supportive communication, not invent learner risk.
- Human review is part of responsible AI delivery.
- Visualizations help learners see class balance, feature differences, and model behavior quickly.
