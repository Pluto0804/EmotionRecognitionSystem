# Baseline Experiment Report

The baseline pipeline evaluates lightweight TF-IDF models before moving to Transformer fine-tuning.

## Summary

Logistic Regression performed best among the traditional models, reaching a test micro-F1 of 0.529. Linear SVM was close in micro-F1 but weaker in macro-F1, while Complement Naive Bayes was fastest but less effective for this multi-label task.

## Test Metrics

| Model | Precision micro | Recall micro | F1 micro | F1 macro |
| --- | ---: | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 0.517 | 0.541 | 0.529 | 0.450 |
| TF-IDF + Linear SVM | 0.473 | 0.569 | 0.517 | 0.422 |
| TF-IDF + Complement Naive Bayes | 0.497 | 0.433 | 0.462 | 0.275 |

These baselines are useful because they are fast to train and make the Transformer gains easier to interpret.
