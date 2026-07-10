import os
import glob
import json
import ast
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

DEFAULT_GOEMOTIONS_LABELS = [
    "admiration", "amusement", "anger", "annoyance", "approval", "caring",
    "confusion", "curiosity", "desire", "disappointment", "disapproval", "disgust",
    "embarrassment", "excitement", "fear", "gratitude", "grief", "joy", "love",
    "nervousness", "optimism", "pride", "realization", "relief", "remorse",
    "sadness", "surprise", "neutral"
]

TEXT_CANDIDATES = ["text", "comment_text", "sentence", "content", "input", "review"]
NON_LABEL_COLUMNS = {
    "id", "text", "comment_text", "sentence", "content", "input", "review",
    "author", "subreddit", "link_id", "parent_id", "created_utc", "rater_id",
    "example_very_unclear", "split", "labels", "label", "label_ids"
}


def _read_label_names(data_dir: str) -> List[str]:
    emotions_path = os.path.join(data_dir, "emotions.txt")
    labels_json_path = os.path.join(data_dir, "labels.json")
    if os.path.exists(emotions_path):
        with open(emotions_path, "r", encoding="utf-8") as f:
            return [line.strip() for line in f if line.strip()]
    if os.path.exists(labels_json_path):
        with open(labels_json_path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            return obj
        if isinstance(obj, dict):
            return [obj[str(i)] for i in range(len(obj))]
    return DEFAULT_GOEMOTIONS_LABELS


def _parse_label_ids(value):
    if pd.isna(value):
        return []
    if isinstance(value, list):
        return [int(x) for x in value]
    s = str(value).strip()
    if not s:
        return []
    # Official tsv: "1,4,7"
    if "," in s and not s.startswith("["):
        return [int(x) for x in s.split(",") if x.strip().isdigit()]
    # Python-list string: "[1, 4, 7]"
    try:
        parsed = ast.literal_eval(s)
        if isinstance(parsed, list):
            return [int(x) for x in parsed]
        if isinstance(parsed, int):
            return [parsed]
    except Exception:
        pass
    if s.isdigit():
        return [int(s)]
    return []


def _tsv_exists(data_dir: str) -> bool:
    return all(os.path.exists(os.path.join(data_dir, name)) for name in ["train.tsv", "dev.tsv", "test.tsv"])


def _load_official_tsv(data_dir: str):
    label_names = _read_label_names(data_dir)
    frames = {}
    for split_name, file_name in [("train", "train.tsv"), ("val", "dev.tsv"), ("test", "test.tsv")]:
        path = os.path.join(data_dir, file_name)
        df = pd.read_csv(path, sep="\t", header=None, names=["text", "label_ids", "comment_id"], dtype=str)
        y = np.zeros((len(df), len(label_names)), dtype=np.int64)
        for i, raw in enumerate(df["label_ids"]):
            for idx in _parse_label_ids(raw):
                if 0 <= idx < len(label_names):
                    y[i, idx] = 1
        frames[split_name] = (df["text"].fillna("").astype(str).tolist(), y)
    return frames["train"], frames["val"], frames["test"], label_names


def _find_text_column(df: pd.DataFrame) -> str:
    for col in TEXT_CANDIDATES:
        if col in df.columns:
            return col
    # Fallback: first object column with reasonably long text
    object_cols = [c for c in df.columns if df[c].dtype == "object"]
    if object_cols:
        return object_cols[0]
    raise ValueError("找不到文本列。请确认数据中有 text/comment_text 等列。")


def _load_csv_data(data_dir: str):
    csv_files = sorted(glob.glob(os.path.join(data_dir, "*.csv")))
    if not csv_files:
        raise FileNotFoundError(f"在 {data_dir} 中没有找到 .csv，也没有找到 train/dev/test.tsv。")

    # Prefer split csv if available
    lower_map = {os.path.basename(p).lower(): p for p in csv_files}
    if {"train.csv", "dev.csv", "test.csv"}.issubset(lower_map) or {"train.csv", "validation.csv", "test.csv"}.issubset(lower_map):
        train_path = lower_map["train.csv"]
        val_path = lower_map.get("dev.csv", lower_map.get("validation.csv"))
        test_path = lower_map["test.csv"]
        df = pd.concat([
            pd.read_csv(train_path).assign(split="train"),
            pd.read_csv(val_path).assign(split="val"),
            pd.read_csv(test_path).assign(split="test"),
        ], ignore_index=True)
    else:
        df = pd.concat([pd.read_csv(p) for p in csv_files], ignore_index=True)

    if "example_very_unclear" in df.columns:
        df = df[df["example_very_unclear"].astype(str).str.lower().isin(["false", "0", "nan"])].copy()

    text_col = _find_text_column(df)
    label_names = _read_label_names(data_dir)

    # Case A: one-hot label columns exist
    one_hot_cols = [c for c in label_names if c in df.columns]
    if len(one_hot_cols) >= 2:
        label_names = one_hot_cols
        y = df[label_names].fillna(0).astype(int).values
    # Case B: label_ids/labels column exists
    elif "label_ids" in df.columns or "labels" in df.columns or "label" in df.columns:
        label_col = "label_ids" if "label_ids" in df.columns else ("labels" if "labels" in df.columns else "label")
        # If labels are label names rather than ids, still try to map them.
        y = np.zeros((len(df), len(label_names)), dtype=np.int64)
        label_to_idx = {name: i for i, name in enumerate(label_names)}
        for i, raw in enumerate(df[label_col]):
            ids = _parse_label_ids(raw)
            if ids:
                for idx in ids:
                    if 0 <= idx < len(label_names):
                        y[i, idx] = 1
            else:
                s = str(raw)
                for name, idx in label_to_idx.items():
                    if name in s:
                        y[i, idx] = 1
    else:
        # Case C: infer all 0/1 numeric columns as labels
        candidate_cols = []
        for c in df.columns:
            if c in NON_LABEL_COLUMNS:
                continue
            vals = set(pd.Series(df[c].dropna().unique()).astype(str).str.lower().tolist())
            if vals.issubset({"0", "1", "0.0", "1.0", "true", "false"}):
                candidate_cols.append(c)
        if not candidate_cols:
            raise ValueError("无法识别标签列。请检查 CSV 是否为 GoEmotions one-hot 或包含 labels/label_ids。")
        label_names = candidate_cols
        y = df[label_names].replace({True: 1, False: 0, "true": 1, "false": 0}).fillna(0).astype(int).values

    texts = df[text_col].fillna("").astype(str).tolist()

    if "split" in df.columns:
        split = df["split"].astype(str).str.lower()
        train_idx = split.isin(["train", "training"]).values
        val_idx = split.isin(["val", "valid", "validation", "dev"]).values
        test_idx = split.isin(["test"]).values
        if train_idx.sum() > 0 and val_idx.sum() > 0 and test_idx.sum() > 0:
            return (
                ([texts[i] for i in np.where(train_idx)[0]], y[train_idx]),
                ([texts[i] for i in np.where(val_idx)[0]], y[val_idx]),
                ([texts[i] for i in np.where(test_idx)[0]], y[test_idx]),
                label_names,
            )

    # No split column: split 80/10/10, stable random seed
    idx = np.arange(len(texts))
    train_idx, temp_idx = train_test_split(idx, test_size=0.2, random_state=42, shuffle=True)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.5, random_state=42, shuffle=True)
    return (
        ([texts[i] for i in train_idx], y[train_idx]),
        ([texts[i] for i in val_idx], y[val_idx]),
        ([texts[i] for i in test_idx], y[test_idx]),
        label_names,
    )


def load_goemotions(data_dir: str):
    if _tsv_exists(data_dir):
        return _load_official_tsv(data_dir)
    return _load_csv_data(data_dir)
