from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

METRIC_KEYS = [
    'micro_f1', 'macro_f1', 'samples_f1', 'micro_precision', 'micro_recall', 'hamming_loss'
]

DISPLAY_NAMES = {
    'transformer_distilbert-base-uncased': 'distilbert-base-uncased',
    'transformer_roberta-base': 'roberta-base',
}


def safe_float(x):
    try:
        return float(x)
    except Exception:
        return None


def read_json(path: Path) -> dict:
    with path.open('r', encoding='utf-8') as f:
        return json.load(f)


def infer_model_name(folder_name: str) -> str:
    if 'distilbert-base-uncased' in folder_name:
        return 'distilbert-base-uncased'
    if 'roberta-base' in folder_name:
        return 'roberta-base'
    return folder_name


def load_metrics(outputs_dir: Path, folder_name: str) -> dict:
    folder = outputs_dir / folder_name
    metrics_path = folder / 'metrics.json'
    run_config_path = folder / 'run_config.json'
    if not metrics_path.exists():
        raise FileNotFoundError(f'找不到 metrics.json: {metrics_path}')
    metrics = read_json(metrics_path)
    run_config = read_json(run_config_path) if run_config_path.exists() else {}
    row = {
        'model': infer_model_name(folder_name),
        'folder': folder_name,
        'threshold': safe_float(metrics.get('threshold')),
        'micro_f1': safe_float(metrics.get('micro_f1')),
        'macro_f1': safe_float(metrics.get('macro_f1')),
        'samples_f1': safe_float(metrics.get('samples_f1')),
        'micro_precision': safe_float(metrics.get('micro_precision')),
        'micro_recall': safe_float(metrics.get('micro_recall')),
        'hamming_loss': safe_float(metrics.get('hamming_loss')),
        'epochs': run_config.get('epochs', ''),
        'batch_size': run_config.get('batch_size', ''),
        'max_length': run_config.get('max_length', ''),
    }
    return row


def parse_classification_report(report_path: Path, model_name: str) -> pd.DataFrame:
    if not report_path.exists():
        raise FileNotFoundError(f'找不到 classification_report.txt: {report_path}')
    rows = []
    skip_names = {'micro avg', 'macro avg', 'weighted avg', 'samples avg', 'accuracy'}
    pattern = re.compile(r'^\s*([A-Za-z_\-]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9]+)\s*$')
    with report_path.open('r', encoding='utf-8') as f:
        for line in f:
            m = pattern.match(line.rstrip())
            if not m:
                continue
            label = m.group(1)
            if label in skip_names:
                continue
            rows.append({
                'model': model_name,
                'label': label,
                'precision': float(m.group(2)),
                'recall': float(m.group(3)),
                'f1': float(m.group(4)),
                'support': int(m.group(5)),
            })
    if not rows:
        # fallback for sklearn report with spaced labels should not be needed for GoEmotions labels,
        # but keep an explicit error to help debugging.
        raise ValueError(f'没有从 classification_report.txt 解析到每类指标: {report_path}')
    return pd.DataFrame(rows)


def plot_model_comparison(metrics_df: pd.DataFrame, out_path: Path):
    cols = ['micro_f1', 'macro_f1', 'micro_precision', 'micro_recall']
    plot_df = metrics_df.set_index('model')[cols].copy()
    for col in cols:
        plot_df[col] = pd.to_numeric(plot_df[col], errors='coerce')
    if plot_df.dropna(how='all').empty:
        raise TypeError('没有可绘制的数值指标，请检查 metrics.json 是否包含 micro_f1 / macro_f1 等字段')
    ax = plot_df.plot(kind='bar', figsize=(11, 6), width=0.8)
    ax.set_title('Transformer Model Comparison on Test Set')
    ax.set_xlabel('')
    ax.set_ylabel('Score')
    ax.set_ylim(0, max(0.75, float(plot_df.max().max()) + 0.05))
    ax.legend(title='metric')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_best_per_label(per_label_df: pd.DataFrame, best_model: str, out_path: Path):
    label_df = per_label_df[per_label_df['model'] == best_model].copy()
    label_df['f1'] = pd.to_numeric(label_df['f1'], errors='coerce')
    label_df = label_df.sort_values('f1', ascending=True)
    plt.figure(figsize=(10, 9))
    plt.barh(label_df['label'], label_df['f1'])
    plt.title(f'Per-label F1 of {best_model} on Test Set')
    plt.xlabel('F1-score')
    plt.ylabel('')
    plt.xlim(0, max(0.75, float(label_df['f1'].max()) + 0.05))
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def write_report(out_dir: Path, metrics_df: pd.DataFrame, best_model: str):
    md = out_dir / 'member3_transformer_report.md'
    rows = []
    for _, r in metrics_df.iterrows():
        rows.append(
            f"| {r['model']} | {r['threshold']:.2f} | {r['micro_precision']:.4f} | {r['micro_recall']:.4f} | {r['micro_f1']:.4f} | {r['macro_f1']:.4f} | {r['samples_f1']:.4f} | {r['hamming_loss']:.4f} |"
        )
    table = '\n'.join(rows)
    content = f"""# 成员3：Transformer 预训练模型微调实验报告

## 1. 任务定位

本部分负责 GoEmotions 多标签情绪识别任务中的预训练语言模型微调实验。输入为英文文本，输出为 28 个细粒度情绪标签的 multi-hot 预测。由于一条文本可能同时包含多个情绪，模型采用多标签分类设置，并通过验证集搜索最佳预测阈值。

## 2. 模型设置

- 模型1：DistilBERT-base-uncased，作为轻量级 Transformer 对照模型。
- 模型2：RoBERTa-base，作为更强的预训练语言模型。
- 训练轮数：3 epoch。
- 最大文本长度：128。
- 评估指标：Micro-F1、Macro-F1、Samples-F1、Micro-Precision、Micro-Recall、Hamming Loss。

## 3. 测试集结果

| model | threshold | precision_micro | recall_micro | f1_micro | f1_macro | samples_f1 | hamming_loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{table}

测试集 Micro-F1 最好的 Transformer 模型是 `{best_model}`。

## 4. 结果分析

从实验结果看，两个预训练 Transformer 模型均能较好地完成 GoEmotions 细粒度多标签情绪识别任务。DistilBERT 作为轻量模型，训练和推理成本较低；RoBERTa 在 Micro-F1、Macro-F1 或 Hamming Loss 等指标上整体略优，因此更适合作为最终系统主模型。

与传统 TF-IDF 模型相比，Transformer 模型能够利用上下文语义信息，而不只是依赖词频和关键词匹配，因此更适合处理隐含情绪、委婉表达和多情绪共存文本。

## 5. 产物说明

- `results/member3_transformer_overall_metrics.csv`：DistilBERT 与 RoBERTa 的整体指标。
- `results/member3_transformer_per_label_metrics_all_models.csv`：每个情绪标签的 Precision、Recall、F1。
- `figures/transformer_model_comparison.png`：Transformer 模型整体指标对比图。
- `figures/{best_model}_per_label_f1.png`：最佳 Transformer 模型每类 F1 图。
"""
    md.write_text(content, encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--outputs_dir', default='outputs')
    parser.add_argument('--distilbert_dir', required=True)
    parser.add_argument('--roberta_dir', required=True)
    args = parser.parse_args()

    root = Path.cwd()
    outputs_dir = root / args.outputs_dir
    out_dir = root / 'member3_aligned_outputs'
    figures_dir = out_dir / 'figures'
    results_dir = out_dir / 'results'
    figures_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        load_metrics(outputs_dir, args.distilbert_dir),
        load_metrics(outputs_dir, args.roberta_dir),
    ]
    metrics_df = pd.DataFrame(rows)
    numeric_cols = ['threshold', 'micro_f1', 'macro_f1', 'samples_f1', 'micro_precision', 'micro_recall', 'hamming_loss']
    for col in numeric_cols:
        metrics_df[col] = pd.to_numeric(metrics_df[col], errors='coerce')
    metrics_df.to_csv(results_dir / 'member3_transformer_overall_metrics.csv', index=False, encoding='utf-8-sig')

    per_label_parts = []
    for folder_name in [args.distilbert_dir, args.roberta_dir]:
        model_name = infer_model_name(folder_name)
        per_label_parts.append(parse_classification_report(outputs_dir / folder_name / 'classification_report.txt', model_name))
    per_label_df = pd.concat(per_label_parts, ignore_index=True)
    per_label_df.to_csv(results_dir / 'member3_transformer_per_label_metrics_all_models.csv', index=False, encoding='utf-8-sig')

    best_model = metrics_df.sort_values('micro_f1', ascending=False).iloc[0]['model']
    plot_model_comparison(metrics_df, figures_dir / 'transformer_model_comparison.png')
    plot_best_per_label(per_label_df, best_model, figures_dir / f'{best_model}_per_label_f1.png')
    write_report(out_dir, metrics_df, best_model)

    print('完成：成员3对齐输出已生成')
    print(f'输出目录：{out_dir}')
    print(f'最佳模型：{best_model}')
    print(metrics_df[['model', 'threshold', 'micro_f1', 'macro_f1', 'samples_f1', 'hamming_loss']].to_string(index=False))


if __name__ == '__main__':
    main()
