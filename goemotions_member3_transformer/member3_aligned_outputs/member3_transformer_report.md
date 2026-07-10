# Transformer Experiment Report

This report compares Transformer models fine-tuned for multi-label emotion recognition on GoEmotions-style data.

## Summary

RoBERTa base achieved the strongest overall result in this run, with a test micro-F1 of 0.597 and macro-F1 of 0.455. DistilBERT was slightly lower but very close, making it a practical option when training or inference speed matters.

## Test Metrics

| Model | Threshold | Precision micro | Recall micro | F1 micro | F1 macro |
| --- | ---: | ---: | ---: | ---: | ---: |
| DistilBERT base uncased | 0.30 | 0.582 | 0.609 | 0.595 | 0.452 |
| RoBERTa base | 0.35 | 0.598 | 0.596 | 0.597 | 0.455 |

## Notes

The task is multi-label classification, so each emotion is scored independently. Threshold selection is important because rare emotions can be missed by a fixed default threshold.
