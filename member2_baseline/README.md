# Traditional ML Baselines

This folder contains TF-IDF based baseline experiments for GoEmotions multi-label classification.

## Models

- TF-IDF + Logistic Regression
- TF-IDF + Linear SVM
- TF-IDF + Complement Naive Bayes

## Run

```bash
python member2_baseline/scripts/run_traditional_baselines.py --help
```

The script trains baseline models, searches thresholds on the validation split, and writes metrics to `results/`.

## Reported Test Results

| Model | Threshold | Micro-F1 | Macro-F1 |
| --- | ---: | ---: | ---: |
| TF-IDF + Logistic Regression | 0.70 | 0.529 | 0.450 |
| TF-IDF + Linear SVM | 0.50 | 0.517 | 0.422 |
| TF-IDF + Complement Naive Bayes | 0.70 | 0.462 | 0.275 |

The baseline results provide a simple reference point for comparing Transformer fine-tuning.
