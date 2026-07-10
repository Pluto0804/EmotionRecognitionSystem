import argparse
import json
import os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from tqdm.auto import tqdm
from sklearn.metrics import (
    f1_score, precision_score, recall_score, hamming_loss,
    classification_report
)
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup

from data_loader import load_goemotions


class GoEmotionsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=128):
        self.texts = texts
        self.labels = labels.astype(np.float32)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            self.texts[idx],
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt"
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.float32)
        return item


def apply_threshold(scores, threshold):
    pred = (scores >= threshold).astype(int)
    empty = pred.sum(axis=1) == 0
    if empty.any():
        pred[empty, np.argmax(scores[empty], axis=1)] = 1
    return pred


def compute_metrics(y_true, scores, threshold=0.3):
    y_pred = apply_threshold(scores, threshold)
    return {
        "threshold": float(threshold),
        "micro_f1": float(f1_score(y_true, y_pred, average="micro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "samples_f1": float(f1_score(y_true, y_pred, average="samples", zero_division=0)),
        "micro_precision": float(precision_score(y_true, y_pred, average="micro", zero_division=0)),
        "micro_recall": float(recall_score(y_true, y_pred, average="micro", zero_division=0)),
        "hamming_loss": float(hamming_loss(y_true, y_pred)),
    }


def find_best_threshold(y_true, scores):
    best = None
    for t in np.arange(0.10, 0.81, 0.05):
        m = compute_metrics(y_true, scores, threshold=float(round(t, 2)))
        if best is None or m["micro_f1"] > best["micro_f1"]:
            best = m
    return best["threshold"], best


@torch.no_grad()
def predict_scores(model, loader, device):
    model.eval()
    all_scores = []
    all_labels = []
    for batch in tqdm(loader, desc="Evaluating", leave=False):
        labels = batch.pop("labels").cpu().numpy()
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        scores = torch.sigmoid(outputs.logits).cpu().numpy()
        all_scores.append(scores)
        all_labels.append(labels)
    return np.vstack(all_scores), np.vstack(all_labels)


def train_one_epoch(model, loader, optimizer, scheduler, device):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="Training", leave=False):
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


def plot_metrics(metrics, out_path):
    keys = ["micro_f1", "macro_f1", "samples_f1", "micro_precision", "micro_recall"]
    values = [metrics[k] for k in keys]
    plt.figure(figsize=(8, 5))
    plt.bar(keys, values)
    plt.ylim(0, 1)
    plt.title("Transformer Metrics on Test Set")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=180)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--model_name", type=str, default="distilbert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--num_workers", type=int, default=0)
    args = parser.parse_args()

    if args.output_dir is None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_model_name = args.model_name.replace("/", "_").replace("\\", "_")
        args.output_dir = os.path.join("outputs", f"transformer_{safe_model_name}_{stamp}")
    os.makedirs(args.output_dir, exist_ok=True)

    (train_texts, y_train), (val_texts, y_val), (test_texts, y_test), label_names = load_goemotions(args.data_dir)
    num_labels = len(label_names)
    print(f"Train/Val/Test: {len(train_texts)} / {len(val_texts)} / {len(test_texts)}")
    print(f"Labels: {num_labels}")

    with open(os.path.join(args.output_dir, "label_names.json"), "w", encoding="utf-8") as f:
        json.dump(label_names, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=num_labels,
        problem_type="multi_label_classification",
        id2label={i: name for i, name in enumerate(label_names)},
        label2id={name: i for i, name in enumerate(label_names)},
    )
    model.to(device)

    train_ds = GoEmotionsDataset(train_texts, y_train, tokenizer, args.max_length)
    val_ds = GoEmotionsDataset(val_texts, y_val, tokenizer, args.max_length)
    test_ds = GoEmotionsDataset(test_texts, y_test, tokenizer, args.max_length)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * 0.1),
        num_training_steps=total_steps
    )

    best_micro_f1 = -1.0
    best_threshold = 0.3
    logs = []
    best_dir = os.path.join(args.output_dir, "best_model")

    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        train_loss = train_one_epoch(model, train_loader, optimizer, scheduler, device)
        val_scores, val_labels = predict_scores(model, val_loader, device)
        threshold, val_metrics = find_best_threshold(val_labels, val_scores)
        val_metrics["epoch"] = epoch
        val_metrics["train_loss"] = float(train_loss)
        logs.append(val_metrics)
        print("Train loss:", train_loss)
        print("Val metrics:", val_metrics)

        if val_metrics["micro_f1"] > best_micro_f1:
            best_micro_f1 = val_metrics["micro_f1"]
            best_threshold = threshold
            os.makedirs(best_dir, exist_ok=True)
            model.save_pretrained(best_dir)
            tokenizer.save_pretrained(best_dir)
            with open(os.path.join(best_dir, "label_names.json"), "w", encoding="utf-8") as f:
                json.dump(label_names, f, ensure_ascii=False, indent=2)
            with open(os.path.join(best_dir, "best_threshold.txt"), "w", encoding="utf-8") as f:
                f.write(str(best_threshold))
            print(f"保存当前最佳模型：micro_f1={best_micro_f1:.4f}, threshold={best_threshold}")

    pd.DataFrame(logs).to_csv(os.path.join(args.output_dir, "training_log.csv"), index=False, encoding="utf-8-sig")

    print("\n加载最佳模型并在测试集评估...")
    best_model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
    test_scores, test_labels = predict_scores(best_model, test_loader, device)
    test_metrics = compute_metrics(test_labels, test_scores, threshold=best_threshold)
    y_test_pred = apply_threshold(test_scores, best_threshold)
    report = classification_report(test_labels, y_test_pred, target_names=label_names, zero_division=0)

    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({
            "best_val_micro_f1": best_micro_f1,
            "best_threshold": best_threshold,
            "test": test_metrics,
        }, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "classification_report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    plot_metrics(test_metrics, os.path.join(args.output_dir, "metrics_bar.png"))

    print("测试集指标：")
    print(json.dumps(test_metrics, ensure_ascii=False, indent=2))
    print(f"完成。结果保存在：{args.output_dir}")


if __name__ == "__main__":
    main()
