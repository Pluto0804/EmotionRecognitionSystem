# GoEmotions Emotion Recognition System

An end-to-end text emotion recognition project based on the GoEmotions dataset. The repository includes data preprocessing, traditional machine-learning baselines, Transformer fine-tuning, and a Streamlit demo for interactive emotion prediction.

## What It Does

- Predicts fine-grained emotions from English text.
- Supports multi-label emotion classification across GoEmotions labels.
- Compares TF-IDF baselines with Transformer models.
- Provides a Streamlit interface with visual emotion scores.
- Optionally generates a short conversational response through an OpenAI-compatible API.

## Repository Layout

```text
.
+-- showcase/                     # Streamlit demo app
+-- goemotions_member3_transformer/ # Transformer training and prediction code
+-- member2_baseline/             # TF-IDF baseline experiments
+-- data/                         # Preprocessing script, figures, and summary stats
+-- .env.example                  # Environment variable template
+-- README.md
```

Large generated files are intentionally not committed, including model weights, raw processed datasets, videos, zip archives, and private key spreadsheets.

## Results Snapshot

| Model | Test micro-F1 | Test macro-F1 |
| --- | ---: | ---: |
| RoBERTa base | 0.597 | 0.455 |
| DistilBERT base uncased | 0.595 | 0.452 |
| TF-IDF + Logistic Regression | 0.529 | 0.450 |
| TF-IDF + Linear SVM | 0.517 | 0.422 |
| TF-IDF + Complement Naive Bayes | 0.462 | 0.275 |

## Quick Start

Create a Python environment and install the demo dependencies:

```bash
pip install -r showcase/requirements.txt
```

Place a trained Hugging Face model directory at:

```text
models/best_model
```

The model directory should contain files such as `config.json`, tokenizer files, `model.safetensors`, `label_names.json`, and optionally `best_threshold.txt`.

You can download the trained RoBERTa model from the project Releases page:

```text
https://github.com/Pluto0804/EmotionRecognitionSystem/releases
```

Download `best_model.zip`, unzip it, and place the extracted `best_model` folder under:

```text
models/best_model
```

Run the app:

```bash
streamlit run showcase/app.py
```

If your model lives elsewhere, point the app to it:

```bash
set GOEMOTIONS_MODEL_DIR=D:\path\to\best_model
streamlit run showcase/app.py
```

## Optional Chat Feedback

The demo can call an OpenAI-compatible chat API to generate a friendly response based on the predicted emotions. Copy `.env.example` to `.env` or set these variables manually:

```bash
set CLOSEAI_API_KEY=your_api_key
set CLOSEAI_BASE_URL=https://api.openai-proxy.org/v1
set CLOSEAI_MODEL=gpt-4o-mini
```

Never commit real API keys.

## Reproducing Experiments

Preprocess the dataset:

```bash
python data/scripts/preprocess_goemotions.py --help
```

Run traditional baselines:

```bash
python member2_baseline/scripts/run_traditional_baselines.py --help
```

Fine-tune a Transformer:

```bash
python goemotions_member3_transformer/train_transformer.py --help
```

Run a single prediction with a trained model:

```bash
python goemotions_member3_transformer/predict.py --model_dir models/best_model --text "I am nervous but excited about tomorrow."
```

## Data and Model Artifacts

This repository does not include the full GoEmotions dataset or trained model weights. Keep them outside Git, or publish large artifacts through GitHub Releases, Hugging Face, or another model hosting service.

The committed `data/stats` and `data/figures` files provide lightweight summaries for understanding the dataset splits.
