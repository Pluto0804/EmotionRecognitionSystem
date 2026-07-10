import argparse
import json
import os

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir", type=str, required=True)
    parser.add_argument("--text", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=5)
    parser.add_argument("--max_length", type=int, default=128)
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)

    label_path = os.path.join(args.model_dir, "label_names.json")
    if os.path.exists(label_path):
        with open(label_path, "r", encoding="utf-8") as f:
            label_names = json.load(f)
    else:
        label_names = [model.config.id2label[i] for i in range(model.config.num_labels)]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    enc = tokenizer(args.text, truncation=True, padding="max_length", max_length=args.max_length, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        logits = model(**enc).logits
        scores = torch.sigmoid(logits).cpu().numpy()[0]

    top_idx = np.argsort(scores)[::-1][:args.top_k]
    print("输入文本：", args.text)
    print("Top emotions:")
    for i in top_idx:
        print(f"  {label_names[i]}: {scores[i]:.4f}")


if __name__ == "__main__":
    main()
