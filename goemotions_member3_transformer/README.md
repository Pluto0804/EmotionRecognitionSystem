# Transformer Emotion Classifier

Training and inference code for fine-tuning Transformer models on GoEmotions-style multi-label emotion classification data.

## Included Files

```text
train_transformer.py      # Fine-tune DistilBERT, RoBERTa, or another Hugging Face model
predict.py                # Run single-text prediction from a trained model
data_loader.py            # Dataset loading utilities
scripts/                  # Report and figure generation scripts
member3_aligned_outputs/  # Lightweight result tables and figures
requirements.txt
```

Large `outputs/` folders and model weights are excluded from Git.

## Install

```bash
pip install -r goemotions_member3_transformer/requirements.txt
```

## Train

```bash
python goemotions_member3_transformer/train_transformer.py --data_dir data/processed --model_name roberta-base --epochs 3 --batch_size 8 --max_length 128
```

Use a smaller batch size if GPU memory is limited.

## Predict

```bash
python goemotions_member3_transformer/predict.py --model_dir models/best_model --text "I am disappointed, but still hopeful."
```

## Reported Results

| Model | Threshold | Micro-F1 | Macro-F1 |
| --- | ---: | ---: | ---: |
| RoBERTa base | 0.35 | 0.597 | 0.455 |
| DistilBERT base uncased | 0.30 | 0.595 | 0.452 |

See `member3_aligned_outputs/` for figures and CSV summaries.
