# Day 6 Answer Key

## Core Vocabulary

- **Preprocessing:** Preparing raw data before model training.
- **Scaling:** Putting numeric features on comparable ranges.
- **KNN:** A classifier that predicts from the labels of nearby examples.
- **Confusion matrix:** A table of actual vs predicted classes.
- **Precision:** Of the students predicted as needing support, how many truly needed support.
- **Recall:** Of the students who truly needed support, how many the model found.
- **F1-score:** A balanced score combining precision and recall.
- **Baseline:** A simple comparison model used to check whether the ML model adds value.

## Expected Mini Project Result

With the provided split, the KNN model should correctly identify most students
who need support. Exact metrics may vary if students change `k` or the feature list.

The important interpretation:

```text
For student-support prediction, recall matters because missing an at-risk learner
is usually more costly than sending an extra supportive message.
```

## Discussion Answers

1. **Why do we scale features before KNN?**  
   Because KNN uses distance. Without scaling, columns with large numbers such as attendance percentage can dominate smaller columns such as quiz count.

2. **Why is accuracy not enough for support-risk prediction?**  
   A model can be accurate overall while still missing the students who need help most.

3. **When should we prefer recall?**  
   When false negatives are costly, such as missing an at-risk student, fraud case, or medical warning.

4. **How does GenAI fit after ML prediction?**  
   ML can detect the pattern or risk. GenAI can translate that prediction into a clear explanation, message, checklist, or tutoring plan.

5. **What must humans still check?**  
   Whether the prediction is fair, whether the message is appropriate, and whether the learner context needs human judgment.
