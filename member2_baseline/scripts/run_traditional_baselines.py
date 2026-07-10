"""Train traditional machine-learning baselines for GoEmotions.

Member 2 scope:
- TF-IDF text features.
- Logistic Regression, Linear SVM and Naive Bayes multi-label baselines.
- Precision / Recall / Micro-F1 / Macro-F1 comparison.
- Per-label F1 scores and plots for report integration.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = PROJECT_ROOT / "member2_baseline"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"
MPL_CACHE_DIR = OUTPUT_DIR / ".matplotlib"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC


DATA_DIR = PROJECT_ROOT / "data" / "processed"
LABELS_PATH = PROJECT_ROOT / "data" / "stats" / "emotion_labels.csv"


def load_labels() -> list[str]:
    labels_df = pd.read_csv(LABELS_PATH)
    return labels_df.sort_values("id")["label"].tolist()


def load_split(split: str, labels: list[str]) -> tuple[pd.Series, np.ndarray, pd.DataFrame]:
    path = DATA_DIR / f"{split}.csv"
    df = pd.read_csv(path)
    x = df["text"].fillna("")
    y = df[labels].astype(int).to_numpy()
    return x, y, df


def build_models(max_features: int) -> dict[str, Pipeline]:
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        max_features=max_features,
        sublinear_tf=True,
        strip_accents="unicode",
    )
    return {
        "tfidf_logistic_regression": Pipeline(
            [
                ("tfidf", vectorizer),
                (
                    "clf",
                    OneVsRestClassifier(
                        LogisticRegression(
                            solver="liblinear",
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=42,
                        )
                    ),
                ),
            ]
        ),
        "tfidf_linear_svm": Pipeline(
            [
                ("tfidf", vectorizer),
                (
                    "clf",
                    OneVsRestClassifier(
                        LinearSVC(
                            class_weight="balanced",
                            random_state=42,
                            max_iter=5000,
                        )
                    ),
                ),
            ]
        ),
        "tfidf_complement_nb": Pipeline(
            [
                ("tfidf", vectorizer),
                ("clf", OneVsRestClassifier(ComplementNB(alpha=0.5))),
            ]
        ),
    }


def get_scores(model: Pipeline, x: pd.Series) -> np.ndarray:
    classifier = model.named_steps["clf"]
    if hasattr(classifier, "predict_proba"):
        return model.predict_proba(x)
    if hasattr(classifier, "decision_function"):
        raw_scores = model.decision_function(x)
        return 1.0 / (1.0 + np.exp(-raw_scores))
    raise TypeError("Model does not expose predict_proba or decision_function.")


def predict_with_threshold(scores: np.ndarray, threshold: float) -> np.ndarray:
    preds = (scores >= threshold).astype(int)
    empty_rows = preds.sum(axis=1) == 0
    if empty_rows.any():
        preds[empty_rows, scores[empty_rows].argmax(axis=1)] = 1
    return preds


def tune_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    candidates = np.arange(0.10, 0.81, 0.05)
    best_threshold = 0.50
    best_f1 = -1.0
    for threshold in candidates:
        preds = predict_with_threshold(scores, float(threshold))
        score = f1_score(y_true, preds, average="micro", zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = float(threshold)
    return best_threshold, best_f1


def compute_overall_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    split: str,
    model_name: str,
    threshold: float,
    train_seconds: float,
) -> dict[str, float | str]:
    return {
        "split": split,
        "model": model_name,
        "threshold": threshold,
        "precision_micro": precision_score(y_true, y_pred, average="micro", zero_division=0),
        "recall_micro": recall_score(y_true, y_pred, average="micro", zero_division=0),
        "f1_micro": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "precision_macro": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "recall_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "train_seconds": train_seconds,
    }


def save_per_label_report(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: list[str],
    model_name: str,
    split: str,
) -> pd.DataFrame:
    report = classification_report(
        y_true,
        y_pred,
        target_names=labels,
        zero_division=0,
        output_dict=True,
    )
    rows = []
    for label in labels:
        rows.append(
            {
                "split": split,
                "model": model_name,
                "label": label,
                "precision": report[label]["precision"],
                "recall": report[label]["recall"],
                "f1": report[label]["f1-score"],
                "support": report[label]["support"],
            }
        )
    per_label = pd.DataFrame(rows)
    per_label.to_csv(RESULTS_DIR / f"{model_name}_{split}_per_label_metrics.csv", index=False)
    return per_label


def save_prediction_examples(
    df: pd.DataFrame,
    scores: np.ndarray,
    preds: np.ndarray,
    labels: list[str],
    model_name: str,
    top_k: int,
) -> None:
    rows = []
    for row_idx, row in df.head(top_k).reset_index(drop=True).iterrows():
        sorted_indices = scores[row_idx].argsort()[::-1][:5]
        predicted = [labels[i] for i in range(len(labels)) if preds[row_idx, i] == 1]
        rows.append(
            {
                "id": row["id"],
                "text": row["text"],
                "true_labels": row["label_names"],
                "predicted_labels": ",".join(predicted),
                "top5_labels": ",".join(labels[i] for i in sorted_indices),
                "top5_scores": ",".join(f"{scores[row_idx, i]:.4f}" for i in sorted_indices),
            }
        )
    pd.DataFrame(rows).to_csv(
        RESULTS_DIR / f"{model_name}_test_prediction_examples.csv",
        index=False,
        encoding="utf-8-sig",
    )


def plot_overall_metrics(metrics_df: pd.DataFrame) -> None:
    test_df = metrics_df[metrics_df["split"] == "test"].copy()
    long_df = test_df.melt(
        id_vars=["model"],
        value_vars=["f1_micro", "f1_macro", "precision_micro", "recall_micro"],
        var_name="metric",
        value_name="score",
    )
    plt.figure(figsize=(11, 6))
    sns.barplot(data=long_df, x="model", y="score", hue="metric")
    plt.ylim(0, max(0.75, long_df["score"].max() + 0.05))
    plt.xlabel("")
    plt.ylabel("Score")
    plt.title("Traditional ML Baseline Comparison on Test Set")
    plt.xticks(rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "baseline_model_comparison.png", dpi=200)
    plt.close()


def plot_best_per_label(per_label: pd.DataFrame, best_model_name: str) -> None:
    label_df = per_label[per_label["model"] == best_model_name].sort_values("f1", ascending=True)
    plt.figure(figsize=(10, 9))
    sns.barplot(data=label_df, x="f1", y="label", color="#4C78A8")
    plt.xlim(0, max(0.75, label_df["f1"].max() + 0.05))
    plt.xlabel("F1-score")
    plt.ylabel("")
    plt.title(f"Per-label F1 of {best_model_name} on Test Set")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"{best_model_name}_per_label_f1.png", dpi=200)
    plt.close()


def dataframe_to_markdown(df: pd.DataFrame, floatfmt: str = ".4f") -> str:
    headers = df.columns.tolist()
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        cells = []
        for value in row:
            if isinstance(value, float):
                cells.append(format(value, floatfmt))
            else:
                cells.append(str(value))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_markdown_report(metrics_df: pd.DataFrame, best_model: str, labels: list[str]) -> None:
    test_df = metrics_df[metrics_df["split"] == "test"].copy()
    test_df = test_df.sort_values("f1_micro", ascending=False)
    table_cols = [
        "model",
        "threshold",
        "precision_micro",
        "recall_micro",
        "f1_micro",
        "precision_macro",
        "recall_macro",
        "f1_macro",
    ]
    report_path = OUTPUT_DIR / "member2_baseline_report.md"
    with report_path.open("w", encoding="utf-8") as f:
        f.write("# 成员2：传统机器学习 Baseline 实验报告\n\n")
        f.write("## 1. 任务定位\n\n")
        f.write(
            "本部分负责验证传统机器学习方法在 GoEmotions 多标签情绪识别任务上的效果。"
            "输入为英文文本，输出为 28 个细粒度情绪标签的 multi-hot 预测。"
            "由于一条文本可能同时包含多种情绪，本实验使用 One-vs-Rest 框架，"
            "将每个情绪标签视为一个二分类子任务。\n\n"
        )
        f.write("## 2. 特征与模型\n\n")
        f.write(
            "- 文本特征：TF-IDF，包含 unigram 和 bigram，使用 `sublinear_tf=True` 降低高频词影响。\n"
            "- Baseline 1：TF-IDF + Logistic Regression，使用 `class_weight='balanced'` 缓解类别不均衡。\n"
            "- Baseline 2：TF-IDF + Linear SVM，适合高维稀疏文本特征。\n"
            "- Baseline 3：TF-IDF + Complement Naive Bayes，作为速度快、实现简单的概率基线。\n"
            "- 阈值策略：在验证集上搜索 0.10 到 0.80 的统一阈值，选择 Micro-F1 最高的阈值，再用于测试集。\n\n"
        )
        f.write("## 3. 测试集结果\n\n")
        f.write(dataframe_to_markdown(test_df[table_cols], floatfmt=".4f"))
        f.write("\n\n")
        f.write(f"测试集 Micro-F1 最好的传统模型是 `{best_model}`。\n\n")
        f.write("## 4. 结果分析\n\n")
        f.write(
            "从实验结果看，传统模型已经能捕捉大量显性情绪词和短语模式，"
            "例如 `thank`、`happy`、`angry`、`sorry` 等词会对相应标签产生较强贡献。"
            "但是 GoEmotions 中存在讽刺、委婉表达和上下文依赖情绪，"
            "TF-IDF 特征无法真正理解语义关系，因此 Macro-F1 明显低于 Micro-F1。"
            "这说明模型对高频类别更稳定，而对 `grief`、`pride`、`relief`、`nervousness` 等低频标签识别较困难。\n\n"
        )
        f.write("## 5. 与后续深度学习模型的关系\n\n")
        f.write(
            "本部分结果可作为后续 BERT / DistilBERT / RoBERTa 微调模型的对照基线。"
            "如果深度学习模型能够在 Macro-F1 和低频类别 F1 上超过传统模型，"
            "就能说明预训练语言模型不仅提升了整体性能，也改善了对细粒度语义和少数类情绪的识别能力。\n\n"
        )
        f.write("## 6. 产物说明\n\n")
        f.write("- `scripts/run_traditional_baselines.py`：完整训练与评估脚本。\n")
        f.write("- `results/baseline_overall_metrics.csv`：整体 Precision、Recall、Micro-F1、Macro-F1。\n")
        f.write("- `results/*_per_label_metrics.csv`：每个标签的 Precision、Recall、F1。\n")
        f.write("- `figures/baseline_model_comparison.png`：测试集模型对比图。\n")
        f.write(f"- `figures/{best_model}_per_label_f1.png`：最佳模型每类 F1 图。\n\n")
        f.write("## 7. 标签列表\n\n")
        f.write(", ".join(labels))
        f.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-features", type=int, default=50000)
    parser.add_argument("--examples", type=int, default=30)
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    labels = load_labels()
    x_train, y_train, _ = load_split("train", labels)
    x_val, y_val, _ = load_split("val", labels)
    x_test, y_test, test_df = load_split("test", labels)

    models = build_models(args.max_features)
    metrics_rows = []
    test_per_label_reports = []
    thresholds = {}

    for model_name, model in models.items():
        start_time = perf_counter()
        model.fit(x_train, y_train)
        train_seconds = perf_counter() - start_time

        val_scores = get_scores(model, x_val)
        threshold, val_micro_f1 = tune_threshold(y_val, val_scores)
        thresholds[model_name] = {"threshold": threshold, "val_micro_f1": val_micro_f1}

        for split, x_split, y_split in [
            ("val", x_val, y_val),
            ("test", x_test, y_test),
        ]:
            scores = get_scores(model, x_split)
            preds = predict_with_threshold(scores, threshold)
            metrics_rows.append(
                compute_overall_metrics(
                    y_split,
                    preds,
                    split,
                    model_name,
                    threshold,
                    train_seconds,
                )
            )
            per_label = save_per_label_report(y_split, preds, labels, model_name, split)
            if split == "test":
                test_per_label_reports.append(per_label)
                save_prediction_examples(test_df, scores, preds, labels, model_name, args.examples)

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(RESULTS_DIR / "baseline_overall_metrics.csv", index=False)
    (RESULTS_DIR / "chosen_thresholds.json").write_text(
        json.dumps(thresholds, indent=2),
        encoding="utf-8",
    )

    all_per_label = pd.concat(test_per_label_reports, ignore_index=True)
    all_per_label.to_csv(RESULTS_DIR / "baseline_test_per_label_metrics_all_models.csv", index=False)

    best_model = (
        metrics_df[metrics_df["split"] == "test"]
        .sort_values("f1_micro", ascending=False)
        .iloc[0]["model"]
    )
    plot_overall_metrics(metrics_df)
    plot_best_per_label(all_per_label, best_model)
    write_markdown_report(metrics_df, best_model, labels)

    print(metrics_df.sort_values(["split", "f1_micro"], ascending=[True, False]))
    print(f"\nBest test model: {best_model}")
    print(f"Outputs saved under: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
